module gev_data
  ! Shared data module replacing COMMON blocks.
  ! Holds the observation arrays and model chromosome (component flags).
  implicit none

  integer, parameter :: MAXDATA = 4000
  integer, parameter :: MAXPARAMS = 20

  ! Observation arrays (set before calling sceua)
  real(8), dimension(MAXDATA) :: T_vector   ! time in fractional years
  real(8), dimension(MAXDATA) :: Y          ! monthly/yearly sea-level maxima (m)
  real(8), dimension(MAXDATA) :: serieCV    ! covariate time series (e.g. MMA)
  integer                     :: ndata      ! number of observations

  ! Chromosome: binary flags controlling which model components are active
  !   icromo(1) = annual seasonal cycle        (b1, b2)
  !   icromo(2) = semiannual seasonal cycle    (b3, b4)
  !   icromo(3) = triannual seasonal cycle     (b5, b6)
  !   icromo(4) = long-term trend in location  (bLT)
  !   icromo(5) = covariate in location        (bCI)
  !   icromo(6) = covariate in scale           (cCI)
  !   icromo(7) = nodal tidal cycle (18.61 yr) (bN1, bN2)
  !   icromo(8) = perigean tidal cycle (4.425 yr) (bP1, bP2)
  !   icromo(9) = annual seasonal cycle in scale (a1, a2)
  integer, dimension(9) :: icromo

end module gev_data
