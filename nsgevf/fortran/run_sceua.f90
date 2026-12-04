subroutine run_sceua(t_in, y_in, ci_in, n,          &
                     chromosome, nchrom,              &
                     bl, bu, nopt,                    &
                     maxn, kstop, pcento, ngs, iseed, &
                     best_ll, best_params,            &
                     hessian, calc_hessian,           &
                     cix_in, nx, ncovx_in)
  ! Top-level entry point: load data, run SCE-UA, optionally compute Hessian.
  !
  ! Arguments
  ! ---------
  ! t_in(n)         : time vector in fractional years
  ! y_in(n)         : sea-level block maxima (m)
  ! ci_in(n)        : covariate time series (e.g. MMA); pass zeros if unused
  ! n               : number of observations
  ! chromosome(nchrom) : binary flags (0/1) for model components (length 9)
  ! nchrom          : length of chromosome array (must be 9)
  ! bl(nopt)        : lower bounds for each parameter
  ! bu(nopt)        : upper bounds for each parameter
  ! nopt            : number of optimized parameters
  ! maxn            : maximum number of likelihood evaluations
  ! kstop           : number of shuffling loops without improvement before stopping
  ! pcento          : required percentage improvement in kstop loops
  ! ngs             : number of complexes
  ! iseed           : random seed (use 1969 for reproducibility)
  !
  ! Returns
  ! -------
  ! best_ll         : best log-likelihood found (positive; negated internally)
  ! best_params(nopt) : best-fit parameter vector
  ! hessian(nopt,nopt): numerical Hessian of negative log-likelihood at best_params
  ! calc_hessian    : integer flag; 1 = compute hessian, 0 = skip (return zeros)
  ! cix_in(n,nx)    : additional location covariates, one per column
  ! nx              : number of columns of cix_in (>= 1; pass a zero column if unused)
  ! ncovx_in        : number of columns actually used (0..min(nx, MAXCOV)); their
  !                   coefficients are the last ncovx_in entries of the parameter vector

  use gev_data
  implicit none

  ! Inputs
  integer, intent(in)  :: n, nchrom, nopt, maxn, kstop, ngs, iseed, calc_hessian
  integer, intent(in)  :: nx, ncovx_in
  real(8), intent(in)  :: t_in(n), y_in(n), ci_in(n)
  real(8), intent(in)  :: cix_in(n, nx)
  integer, intent(in)  :: chromosome(nchrom)
  real(8), intent(in)  :: bl(nopt), bu(nopt)
  real(8), intent(in)  :: pcento

  ! Outputs
  real(8), intent(out) :: best_ll
  real(8), intent(out) :: best_params(nopt)
  real(8), intent(out) :: hessian(nopt, nopt)

  ! SCE-UA internal workspace
  integer, parameter   :: MAXSTORE = 100000
  real(8)              :: fstorage(MAXSTORE, 1)
  real(8)              :: a(MAXPARAMS)      ! initial parameter guess (midpoint of bounds)
  real(8)              :: bestx(MAXPARAMS)
  real(8)              :: bestf
  integer              :: icall
  integer              :: npg, nps, nspl, mings, iniflg, iprint, i, j, nexp

  ! -----------------------------------------------------------------
  ! Load data into module arrays
  ! -----------------------------------------------------------------
  ndata = n
  T_vector(1:n) = t_in(1:n)
  Y(1:n)        = y_in(1:n)
  serieCV(1:n)  = ci_in(1:n)

  ncovx = max(0, min(ncovx_in, nx, MAXCOV))
  do j = 1, ncovx
    serieCVx(1:n, j) = cix_in(1:n, j)
  end do

  icromo = 0                     ! flags not passed are off (not left from a previous call)
  do i = 1, min(nchrom, 9)
    if (chromosome(i) == 1) icromo(i) = 1   ! same test the likelihood uses
  end do

  ! nopt must equal the parameters the flags and extra covariates imply, or
  ! functn would read past x(nopt); refuse rather than fit a different model
  nexp = 3 + 2 * (icromo(1) + icromo(2) + icromo(3) + icromo(7) + icromo(8) + icromo(9)) &
           + icromo(4) + icromo(5) + icromo(6) + ncovx
  if (nopt /= nexp .or. ncovx_in > min(nx, MAXCOV) .or. nopt > MAXPARAMS) then
    write(*, '(a,i4,a,i4,a,i4)') ' run_sceua: nopt =', nopt, ' but the chromosome and ', ncovx_in, &
                                  ' extra covariate(s) imply', nexp
    best_ll = -huge(1.0d0)
    best_params = 0.0d0
    hessian = 0.0d0
    return
  end if

  ! -----------------------------------------------------------------
  ! SCE-UA control parameters (default mode: let SCE-UA set npg etc.)
  ! -----------------------------------------------------------------
  npg    = 2 * nopt + 1
  nps    = nopt + 1
  nspl   = npg
  mings  = ngs
  iniflg = 0
  iprint = 0

  ! Initial guess: midpoint of bounds
  do i = 1, nopt
    a(i) = 0.5d0 * (bl(i) + bu(i))
  end do

  ! -----------------------------------------------------------------
  ! Run SCE-UA optimization
  ! -----------------------------------------------------------------
  call sceua(a, bl, bu, nopt, maxn, kstop, pcento, iseed,   &
             ngs, npg, nps, nspl, mings, iniflg, iprint,    &
             fstorage, 1, icall, bestf, bestx)

  best_ll = -bestf                ! convert back to positive log-likelihood
  best_params(1:nopt) = bestx(1:nopt)

  ! -----------------------------------------------------------------
  ! Optionally compute Hessian at best_params
  ! -----------------------------------------------------------------
  hessian = 0.0d0
  if (calc_hessian == 1) then
    call compute_hessian(nopt, bestx, hessian)
  end if

end subroutine run_sceua
