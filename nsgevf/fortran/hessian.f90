real(8) function second_derivative(nopt, best_params, i, j)
  ! Compute the (i,j) element of the numerical Hessian of the
  ! negative log-likelihood at best_params using finite differences.
  !
  ! Uses the mixed second-derivative formula:
  !   d2f/dxi dxj ~ [f(x+ei+ej) - f(x+ei) - f(x+ej) + f(x)] / h^2
  ! which reduces to d2f/dxi^2 when i==j (since ei+ei = 2*ei).
  !
  ! Note: functn returns the NEGATIVE log-likelihood, so the Hessian
  ! of functn is the negative of the Hessian of the log-likelihood.
  ! Inverting it gives the covariance matrix (standard errors).

  implicit none

  integer, intent(in) :: nopt, i, j
  real(8), intent(in) :: best_params(nopt)

  real(8), parameter  :: h = 1.0d-4

  real(8) :: step(nopt)        ! perturbation direction (ei + ej)
  real(8) :: x_ij(nopt)        ! best_params + step
  real(8) :: x_k(nopt)         ! best_params + ek  (loop variable)
  real(8) :: val0              ! f(x)
  real(8) :: val_ij            ! f(x + ei + ej)
  real(8) :: correction        ! sum over k of alpha_k * f(x + ek)
  integer :: k

  real(8) :: functn  ! external function declaration
  external functn

  ! alpha(k) = step(i)*delta(k,i) + step(j)*delta(k,j), but step = ei+ej
  ! so alpha(i) and alpha(j) are 1 (or 2 if i==j)

  ! Build step vector: ei + ej
  step = 0.0d0
  step(i) = step(i) + 1.0d0
  step(j) = step(j) + 1.0d0

  ! f(x)
  val0 = functn(nopt, best_params)

  ! f(x + h*(ei+ej))
  x_ij = best_params + h * step
  val_ij = functn(nopt, x_ij)

  ! Sum: for each dimension k, subtract step(k) * f(x + h*ek)
  correction = 0.0d0
  do k = 1, nopt
    if (step(k) /= 0.0d0) then
      x_k = best_params
      x_k(k) = x_k(k) + h
      correction = correction + step(k) * functn(nopt, x_k)
    end if
  end do

  second_derivative = (val_ij - correction + val0 * (sum(step) - 1.0d0)) / (h * h)

end function second_derivative


subroutine compute_hessian(nopt, best_params, hessian)
  ! Compute the full nopt x nopt numerical Hessian matrix of functn
  ! at best_params and return it.
  !
  ! Invert this matrix in Python (numpy.linalg.inv) to get the
  ! parameter covariance matrix; sqrt of diagonal = standard errors.

  implicit none

  integer, intent(in)  :: nopt
  real(8), intent(in)  :: best_params(nopt)
  real(8), intent(out) :: hessian(nopt, nopt)

  integer :: i, j

  real(8) :: second_derivative
  external second_derivative

  do i = 1, nopt
    do j = 1, nopt
      hessian(i, j) = second_derivative(nopt, best_params, i, j)
    end do
  end do

end subroutine compute_hessian
