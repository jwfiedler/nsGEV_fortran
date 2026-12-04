real(8) function functn(nopt, x)
  ! GEV log-likelihood function for nonstationary extreme value analysis.
  !
  ! The model allows the location parameter (mu) to vary with:
  !   - Annual, semiannual, and quarterly seasonal cycles
  !   - A long-term trend (exponential form: b0 * exp(bLT * T))
  !   - A covariate (e.g. mean monthly anomaly)
  !   - Nodal (18.61-year) and perigean (4.425-year) tidal cycles
  ! The scale parameter (psi) can also include an annual seasonal cycle
  ! and/or a covariate term.
  !
  ! Optional additional location covariates (gev_data%serieCVx, ncovx of
  ! them) each add bX(j) * serieCVx(i,j) to the location; their coefficients
  ! are the last ncovx entries of x().
  !
  ! Parameters are selected by the chromosome flags in gev_data%icromo.
  ! Returns the NEGATIVE log-likelihood (SCE-UA minimizes).

  use gev_data
  implicit none

  integer, intent(in) :: nopt
  real(8), intent(in) :: x(nopt)

  ! Local arrays
  real(8) :: amut(MAXDATA)    ! location parameter at each time step
  real(8) :: apsit(MAXDATA)   ! scale parameter at each time step
  real(8) :: factor(MAXDATA)  ! GEV validity check: 1 + xi*(y-mu)/psi

  ! Model parameters
  real(8) :: b0, a0, g0
  real(8) :: b1, b2, b3, b4, b5, b6
  real(8) :: bLT, bCI, cCI
  real(8) :: bN1, bN2, bP1, bP2
  real(8) :: a1, a2
  real(8) :: bX(MAXCOV)

  ! Angular frequencies
  real(8), parameter :: pi    = 3.141592653589793d0
  real(8), parameter :: ak    = 2.0d0 * pi            ! annual
  real(8), parameter :: ak2   = 2.0d0 * ak            ! semiannual
  real(8), parameter :: ak3   = 4.0d0 * ak            ! quarterly (4 cycles/yr, 8*pi rad/yr)
  real(8), parameter :: ak18  = 2.0d0 * pi / 18.61d0  ! nodal
  real(8), parameter :: ak4   = 2.0d0 * pi / 4.425d0  ! perigean

  real(8) :: T, loglik
  integer  :: i, j, k, nviolate

  ! -----------------------------------------------------------------
  ! Unpack parameters from x() according to active chromosome flags
  ! -----------------------------------------------------------------
  b0  = x(1)
  a0  = x(2)
  g0  = x(3)

  b1  = 0.0d0; b2  = 0.0d0
  b3  = 0.0d0; b4  = 0.0d0
  b5  = 0.0d0; b6  = 0.0d0
  bLT = 0.0d0
  bCI = 0.0d0; cCI = 0.0d0
  bN1 = 0.0d0; bN2 = 0.0d0
  bP1 = 0.0d0; bP2 = 0.0d0
  a1  = 0.0d0; a2  = 0.0d0

  k = 4

  if (icromo(1) == 1) then
    b1 = x(k);   b2 = x(k+1);  k = k + 2
  end if

  if (icromo(2) == 1) then
    b3 = x(k);   b4 = x(k+1);  k = k + 2
  end if

  if (icromo(3) == 1) then
    b5 = x(k);   b6 = x(k+1);  k = k + 2
  end if

  if (icromo(4) == 1) then
    bLT = x(k);  k = k + 1
  end if

  if (icromo(5) == 1) then
    bCI = x(k);  k = k + 1
  end if

  if (icromo(6) == 1) then
    cCI = x(k);  k = k + 1
  end if

  if (icromo(7) == 1) then
    bN1 = x(k);  bN2 = x(k+1);  k = k + 2
  end if

  if (icromo(8) == 1) then
    bP1 = x(k);  bP2 = x(k+1);  k = k + 2
  end if

  if (icromo(9) == 1) then
    a1 = x(k);   a2 = x(k+1);  k = k + 2
  end if

  bX = 0.0d0
  do j = 1, ncovx
    bX(j) = x(k);  k = k + 1
  end do

  ! -----------------------------------------------------------------
  ! Evaluate location and scale at each observation
  ! -----------------------------------------------------------------
  nviolate = 0

  do i = 1, ndata
    T = T_vector(i)

    amut(i) = b0 * exp(bLT * T)                          &
            + b1  * cos(ak   * T) + b2  * sin(ak   * T)  &
            + b3  * cos(ak2  * T) + b4  * sin(ak2  * T)  &
            + b5  * cos(ak3  * T) + b6  * sin(ak3  * T)  &
            + bN1 * cos(ak18 * T) + bN2 * sin(ak18 * T)  &
            + bP1 * cos(ak4  * T) + bP2 * sin(ak4  * T)  &
            + bCI * serieCV(i)
    do j = 1, ncovx
      amut(i) = amut(i) + bX(j) * serieCVx(i, j)
    end do

    apsit(i) = a0 + a1 * cos(ak * T) + a2 * sin(ak * T) + cCI * serieCV(i)

    factor(i) = 1.0d0 + g0 * (Y(i) - amut(i)) / apsit(i)

    if (factor(i) <= 0.0d0) nviolate = nviolate + 1
    if (apsit(i)  <= 0.0d0) nviolate = nviolate + 1
  end do

  ! -----------------------------------------------------------------
  ! Compute log-likelihood (return large penalty if constraints violated)
  ! -----------------------------------------------------------------
  if (nviolate > 0) then
    functn = 1.0d6   ! penalty: SCE-UA minimizes, so large = bad
    return
  end if

  loglik = 0.0d0

  if (abs(g0) > 0.001d0) then
    ! General GEV (non-Gumbel)
    do i = 1, ndata
      loglik = loglik                                              &
             - log(apsit(i))                                       &
             - (1.0d0 + 1.0d0/g0) * log(factor(i))               &
             - factor(i)**(-1.0d0/g0)
    end do
  else
    ! Gumbel limit (xi -> 0)
    do i = 1, ndata
      loglik = loglik                                              &
             - log(apsit(i))                                       &
             - (Y(i) - amut(i)) / apsit(i)                        &
             - exp(-(Y(i) - amut(i)) / apsit(i))
    end do
  end if

  functn = -loglik   ! negate: SCE-UA minimizes

  return
end function functn


subroutine check_bounds(nopt, x, bl, bu, ibound)
  ! Check whether a trial point x lies within the parameter bounds.
  !
  ! ibound = 0  no violation
  ! ibound = 1  at least one bound violated
  implicit none

  integer, intent(in)  :: nopt
  real(8), intent(in)  :: x(nopt), bl(nopt), bu(nopt)
  integer, intent(out) :: ibound

  integer :: ii

  ibound = 0
  do ii = 1, nopt
    if (x(ii) < bl(ii) .or. x(ii) > bu(ii)) then
      ibound = 1
      return
    end if
  end do

end subroutine check_bounds
