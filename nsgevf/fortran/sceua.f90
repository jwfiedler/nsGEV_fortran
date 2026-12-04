! Shuffled Complex Evolution (SCE-UA) global optimizer
! Original algorithm by Qingyun Duan, University of Arizona, 1990-1992.
! Reference: Duan, Q., S. Sorooshian, and V.K. Gupta (1992),
!   "Effective and Efficient Global Optimization for Conceptual
!    Rainfall-Runoff Models", Water Resources Research, 28(4), 1015-1031.
!
! Modifications from the original:
!   - Converted from fixed-form FORTRAN 77 to free-form Fortran 90
!   - COMMON blocks removed; data passed via gev_data module
!   - File I/O (sceout.dat) removed; progress written to stdout
!   - convergence criterion (pcento check) re-enabled
!   - chkcst renamed to check_bounds (defined in likelihood.f90)

subroutine sceua(a, bl, bu, nopt, maxn, kstop, pcento, iseed,  &
                 ngs, npg, nps, nspl, mings, iniflg, iprint,   &
                 fstorage, irun, icall, bestf, bestx)

  implicit none

  ! Arguments
  integer, intent(in)    :: nopt, maxn, kstop, ngs, npg, nps, nspl
  integer, intent(in)    :: mings, iniflg, iprint, irun
  integer, intent(inout) :: iseed
  real(8), intent(inout) :: a(nopt)
  real(8), intent(in)    :: bl(nopt), bu(nopt)
  real(8), intent(in)    :: pcento
  real(8), intent(inout) :: fstorage(100000, 1)
  integer, intent(out)   :: icall
  real(8), intent(out)   :: bestf
  real(8), intent(out)   :: bestx(nopt)

  ! Local arrays
  integer, parameter :: MAXPOP = 20000, MAXPAR = 24, MAXSUB = 500
  real(8) :: x(MAXPOP, MAXPAR), xx(MAXPAR)
  real(8) :: worstx(MAXPAR), xf(MAXPOP)
  real(8) :: s(MAXSUB, MAXPAR), sf(MAXSUB)
  real(8) :: cx(MAXPOP, MAXPAR), cf(MAXPOP)
  real(8) :: xnstd(MAXPAR), bound(MAXPAR), criter(21), unit(MAXPAR)
  integer :: lcs(MAXSUB)

  ! Local scalars
  integer :: nloop, loop, igs, nopt1, nopt2, npt, ngs1, npt1
  integer :: ngs2, i, j, k, k1, k2, l, ipcnvg, iseed1
  real(8) :: fa, bestf_val, worstf, gnrng, denomi, timeou, rand

  real(8) :: functn
  external functn

  interface
    real(8) function ran1(idum)
      integer, intent(inout) :: idum
    end function ran1
  end interface

  ! Initialise
  nloop = 0;  loop = 0;  igs = 0
  nopt1 = min(nopt, 8);  nopt2 = min(nopt, 12)
  iseed1 = -abs(iseed)
  npt   = ngs * npg;  ngs1 = ngs;  npt1 = npt

  do j = 1, nopt
    bound(j) = bu(j) - bl(j)
    unit(j)  = 1.0d0
  end do

  ! Evaluate initial point
  fa = functn(nopt, a)

  ! Generate initial population
  if (iniflg == 1) then
    x(1, 1:nopt) = a(1:nopt)
    xf(1) = fa
    fstorage(1, irun) = fa
    icall = 1
  else
    call getpnt(nopt, 1, iseed1, xx, bl, bu, unit, bl)
    x(1, 1:nopt) = xx(1:nopt)
    xf(1) = functn(nopt, xx)
    fstorage(1, irun) = xf(1)
    icall = 1
  end if
  if (icall >= maxn) go to 9000

  do i = 2, npt1
    call getpnt(nopt, 1, iseed1, xx, bl, bu, unit, bl)
    x(i, 1:nopt) = xx(1:nopt)
    xf(i) = functn(nopt, xx)
    fstorage(i, irun) = min(fstorage(i-1, irun), xf(i))
    icall = icall + 1
    if (icall >= maxn) then
      npt1 = i
      go to 45
    end if
  end do

45 call sort(npt1, nopt, x, xf)

  bestx(1:nopt)  = x(1, 1:nopt)
  worstx(1:nopt) = x(npt1, 1:nopt)
  bestf  = xf(1)
  worstf = xf(npt1)

  call parstt(npt1, nopt, x, xnstd, bound, gnrng, ipcnvg)

  write(*, '(a,i6,a,g12.5)') '  SCE-UA init: icall=', icall, '  bestf=', bestf
  flush(6)

  if (icall >= maxn)  go to 9000
  if (ipcnvg == 1)    go to 9200

  ! ---- Main loop ----
1000 continue
  nloop = nloop + 1

  do igs = 1, ngs1
    ! Assign points to complex
    do k1 = 1, npg
      k2 = (k1-1)*ngs1 + igs
      cx(k1, 1:nopt) = x(k2, 1:nopt)
      cf(k1) = xf(k2)
    end do

    ! Inner loop: sub-complex evolution
    do loop = 1, nspl
      if (nps == npg) then
        do k = 1, nps
          lcs(k) = k
        end do
        go to 85
      end if

      rand = ran1(iseed1)
      lcs(1) = 1 + int(npg + 0.5d0 - sqrt((npg+0.5d0)**2 - npg*(npg+1)*rand))
      do k = 2, nps
60      rand = ran1(iseed1)
        lcs(k) = 1 + int(npg + 0.5d0 - sqrt((npg+0.5d0)**2 - npg*(npg+1)*rand))
        do k1 = 1, k-1
          if (lcs(k) == lcs(k1)) go to 60
        end do
      end do
      call sort1(nps, lcs)

85    do k = 1, nps
        s(k, 1:nopt) = cx(lcs(k), 1:nopt)
        sf(k) = cf(lcs(k))
      end do

      call cce(nopt, nps, s, sf, bl, bu, xnstd, icall, maxn, iseed1, fstorage, irun)

      do k = 1, nps
        cx(lcs(k), 1:nopt) = s(k, 1:nopt)
        cf(lcs(k)) = sf(k)
      end do

      call sort(npg, nopt, cx, cf)
      if (icall >= maxn) go to 2222
    end do

2222 continue

    do k1 = 1, npg
      k2 = (k1-1)*ngs1 + igs
      x(k2, 1:nopt) = cx(k1, 1:nopt)
      xf(k2) = cf(k1)
    end do
    if (icall >= maxn) go to 3333
  end do

3333 call sort(npt1, nopt, x, xf)

  bestx(1:nopt)  = x(1, 1:nopt)
  worstx(1:nopt) = x(npt1, 1:nopt)
  bestf  = xf(1)
  worstf = xf(npt1)

  call parstt(npt1, nopt, x, xnstd, bound, gnrng, ipcnvg)

  if (mod(nloop, 5) == 0) then
    write(*, '(a,i5,a,i6,a,i6,a,g12.5,a,f8.4)') &
      '  loop=', nloop, '  icall=', icall, '/', maxn, '  bestf=', bestf, '  gnrng=', gnrng
    flush(6)
  end if

  if (icall >= maxn) go to 9000

  ! Check convergence criterion
  criter(20) = bestf
  if (nloop >= kstop + 1) then
    denomi = abs(criter(20-kstop) + criter(20)) / 2.0d0
    if (denomi > 0.0d0) then
      timeou = abs(criter(20-kstop) - criter(20)) / denomi
      if (timeou < pcento) go to 9100
    end if
  end if
  do l = 1, 19
    criter(l) = criter(l+1)
  end do

  if (ipcnvg == 1) go to 9200

  ! Reduce complex count if allowed
  if (ngs1 > mings) then
    ngs2 = ngs1
    ngs1 = ngs1 - 1
    npt1 = ngs1 * npg
    call comp(nopt, npt1, ngs1, ngs2, npg, x, xf, cx, cf)
  end if

  go to 1000

9000 write(*, '(a,i6,a)') '  SCE-UA stopped: max evaluations (', maxn, ') reached.'
  go to 9999
9100 write(*, '(a,f5.2,a,i3,a)') '  SCE-UA converged: criterion unchanged ', &
       pcento*100.0d0, '% over ', kstop, ' loops.'
  go to 9999
9200 write(*, '(a,f8.4,a)') '  SCE-UA converged: parameter space gnrng=', gnrng, ' < 0.001.'
9999 continue

  write(*, '(a,g14.6,a,i6,a)') '  Final bestf=', bestf, '  (', icall, ' evaluations)'
  flush(6)

end subroutine sceua


! --------------------------------------------------------------------
subroutine cce(nopt, nps, s, sf, bl, bu, xnstd, icall, maxn, iseed, fstorage, irun)
  ! Competitive Complex Evolution: generate new trial points within a sub-complex.
  implicit none

  integer, intent(in)    :: nopt, nps, maxn, irun
  integer, intent(inout) :: icall, iseed
  real(8), intent(inout) :: s(500, 24), sf(500)
  real(8), intent(in)    :: bl(24), bu(24), xnstd(24)
  real(8), intent(inout) :: fstorage(100000, 1)

  real(8), parameter :: alpha = 1.0d0, beta = 0.5d0
  real(8) :: sb(24), sw(24), ce(24), snew(24)
  real(8) :: fw, fnew
  integer :: n, m, j, ibound

  real(8) :: functn
  external functn

  interface
    real(8) function ran1(idum)
      integer, intent(inout) :: idum
    end function ran1
  end interface

  n = nps;  m = nopt
  fw = sf(n)

  sb(1:m)  = s(1, 1:m)
  sw(1:m)  = s(n, 1:m)
  ce(1:m)  = 0.0d0
  do j = 1, m
    ce(j) = sum(s(1:n-1, j)) / dble(n-1)
  end do

  ! Reflection
  snew(1:m) = ce(1:m) + alpha * (ce(1:m) - sw(1:m))
  call check_bounds(nopt, snew, bl, bu, ibound)
  if (ibound >= 1) call getpnt(nopt, 2, iseed, snew, bl, bu, xnstd, sb)

  fnew = functn(nopt, snew)
  fstorage(icall, irun) = min(fstorage(icall-1, irun), fnew)
  icall = icall + 1
  if (fnew <= fw) go to 2000
  if (icall >= maxn) go to 3000

  ! Contraction
  snew(1:m) = ce(1:m) - beta * (ce(1:m) - sw(1:m))
  fnew = functn(nopt, snew)
  fstorage(icall, irun) = min(fstorage(icall-1, irun), fnew)
  icall = icall + 1
  if (fnew <= fw) go to 2000
  if (icall >= maxn) go to 3000

  ! Random point
  call getpnt(nopt, 2, iseed, snew, bl, bu, xnstd, sb)
  fnew = functn(nopt, snew)
  fstorage(icall, irun) = min(fstorage(icall-1, irun), fnew)
  icall = icall + 1

2000 s(n, 1:m) = snew(1:m)
  sf(n) = fnew
3000 return
end subroutine cce


! --------------------------------------------------------------------
subroutine getpnt(nopt, idist, iseed, x, bl, bu, std, xi)
  ! Generate a new point within the feasible region.
  ! idist=1: uniform distribution; idist=2: Gaussian distribution.
  implicit none

  integer, intent(in)    :: nopt, idist
  integer, intent(inout) :: iseed
  real(8), intent(out)   :: x(24)
  real(8), intent(in)    :: bl(24), bu(24), std(24), xi(24)

  real(8) :: rand
  integer :: j, ibound

  interface
    real(8) function ran1(idum)
      integer, intent(inout) :: idum
    end function ran1
    real(8) function gasdev(idum)
      integer, intent(inout) :: idum
    end function gasdev
  end interface

1 do j = 1, nopt
2   if (idist == 1) rand = ran1(iseed)
    if (idist == 2) rand = gasdev(iseed)
    x(j) = xi(j) + std(j) * rand * (bu(j) - bl(j))
    call check_bounds(1, x(j), bl(j), bu(j), ibound)
    if (ibound >= 1) go to 2
  end do
  call check_bounds(nopt, x, bl, bu, ibound)
  if (ibound >= 1) go to 1

end subroutine getpnt


! --------------------------------------------------------------------
subroutine parstt(npt, nopt, x, xnstd, bound, gnrng, ipcnvg)
  ! Check parameter convergence: compute normalized geometric range.
  implicit none

  integer, intent(in)  :: npt, nopt
  real(8), intent(in)  :: x(20000, 24), bound(24)
  real(8), intent(out) :: xnstd(24), gnrng
  integer, intent(out) :: ipcnvg

  real(8), parameter :: delta = 1.0d-20, peps = 1.0d-3
  real(8) :: xmax, xmin, xsum1, xsum2, xmean, gsum
  integer :: k, i

  gsum = 0.0d0
  do k = 1, nopt
    xmax  = -1.0d+20;  xmin = 1.0d+20
    xsum1 = 0.0d0;     xsum2 = 0.0d0
    do i = 1, npt
      xmax  = max(x(i,k), xmax)
      xmin  = min(x(i,k), xmin)
      xsum1 = xsum1 + x(i,k)
      xsum2 = xsum2 + x(i,k)**2
    end do
    xmean    = xsum1 / dble(npt)
    xnstd(k) = max(xsum2/dble(npt) - xmean**2, delta)
    xnstd(k) = sqrt(xnstd(k)) / bound(k)
    gsum     = gsum + log(delta + (xmax - xmin) / bound(k))
  end do
  gnrng   = exp(gsum / dble(nopt))
  ipcnvg  = 0
  if (gnrng <= peps) ipcnvg = 1

end subroutine parstt


! --------------------------------------------------------------------
subroutine comp(n, npt, ngs1, ngs2, npg, a, af, b, bf)
  ! Reduce population from ngs2 to ngs1 complexes.
  implicit none

  integer, intent(in)    :: n, npt, ngs1, ngs2, npg
  real(8), intent(inout) :: a(20000, 24), af(20000)
  real(8), intent(out)   :: b(20000, 24), bf(20000)

  integer :: igs, ipg, k1, k2, i, j

  do igs = 1, ngs1
    do ipg = 1, npg
      k1 = (ipg-1)*ngs2 + igs
      k2 = (ipg-1)*ngs1 + igs
      b(k2, 1:n) = a(k1, 1:n)
      bf(k2) = af(k1)
    end do
  end do

  do j = 1, npt
    a(j, 1:n) = b(j, 1:n)
    af(j) = bf(j)
  end do

end subroutine comp


! --------------------------------------------------------------------
subroutine sort(n, m, rb, ra)
  ! Sort ra(n) ascending; rearrange rb(n,m) correspondingly.
  ! Adapted from Numerical Recipes (Press et al.).
  implicit none

  integer, intent(in)    :: n, m
  real(8), intent(inout) :: ra(20000), rb(20000, 24)

  integer :: iwk(20000)
  real(8) :: wk(20000, 24)
  integer :: i, j

  call indexx(n, ra, iwk)
  wk(1:n, 1) = ra(1:n)
  ra(1:n)    = wk(iwk(1:n), 1)
  do j = 1, m
    wk(1:n, j) = rb(1:n, j)
  end do
  do j = 1, m
    do i = 1, n
      rb(i, j) = wk(iwk(i), j)
    end do
  end do

end subroutine sort


! --------------------------------------------------------------------
subroutine sort1(n, ra)
  ! Heapsort of integer array ra(n) in ascending order.
  implicit none
  integer, intent(in)    :: n
  integer, intent(inout) :: ra(n)
  integer :: l, ir, i, j, rra

  l  = n/2 + 1
  ir = n
10 continue
  if (l > 1) then
    l   = l - 1
    rra = ra(l)
  else
    rra    = ra(ir)
    ra(ir) = ra(1)
    ir     = ir - 1
    if (ir == 1) then
      ra(1) = rra
      return
    end if
  end if
  i = l;  j = l + l
20 if (j <= ir) then
    if (j < ir) then
      if (ra(j) < ra(j+1)) j = j + 1
    end if
    if (rra < ra(j)) then
      ra(i) = ra(j);  i = j;  j = j + j
    else
      j = ir + 1
    end if
    go to 20
  end if
  ra(i) = rra
  go to 10
end subroutine sort1


! --------------------------------------------------------------------
subroutine indexx(n, arrin, indx)
  ! Return index array that sorts arrin in ascending order.
  ! Adapted from Numerical Recipes (Press et al.).
  implicit none
  integer, intent(in)  :: n
  real(8), intent(in)  :: arrin(n)
  integer, intent(out) :: indx(n)
  integer :: l, ir, i, j, indxt
  real(8) :: q

  do j = 1, n
    indx(j) = j
  end do
  l  = n/2 + 1
  ir = n
10 continue
  if (l > 1) then
    l      = l - 1
    indxt  = indx(l)
    q      = arrin(indxt)
  else
    indxt  = indx(ir)
    q      = arrin(indxt)
    indx(ir) = indx(1)
    ir     = ir - 1
    if (ir == 1) then
      indx(1) = indxt
      return
    end if
  end if
  i = l;  j = l + l
20 if (j <= ir) then
    if (j < ir) then
      if (arrin(indx(j)) < arrin(indx(j+1))) j = j + 1
    end if
    if (q < arrin(indx(j))) then
      indx(i) = indx(j);  i = j;  j = j + j
    else
      j = ir + 1
    end if
    go to 20
  end if
  indx(i) = indxt
  go to 10
end subroutine indexx


! --------------------------------------------------------------------
real(8) function ran1(idum)
  ! Uniform random number generator [0,1).
  ! Adapted from Numerical Recipes (Press et al.).
  implicit none
  integer, intent(inout) :: idum

  integer, parameter :: m1=259200, ia1=7141,  ic1=54773
  integer, parameter :: m2=134456, ia2=8121,  ic2=28411
  integer, parameter :: m3=243000, ia3=4561,  ic3=51349
  real(8), parameter :: rm1=3.8580247d-6, rm2=7.4373773d-6

  real(8), save :: r(97)
  integer, save :: ix1, ix2, ix3, iff
  integer :: j
  data iff / 0 /

  if (idum < 0 .or. iff == 0) then
    iff = 1
    ix1 = mod(ic1 - idum, m1)
    ix1 = mod(ia1*ix1 + ic1, m1)
    ix2 = mod(ix1, m2)
    ix1 = mod(ia1*ix1 + ic1, m1)
    ix3 = mod(ix1, m3)
    do j = 1, 97
      ix1 = mod(ia1*ix1 + ic1, m1)
      ix2 = mod(ia2*ix2 + ic2, m2)
      r(j) = (dble(ix1) + dble(ix2)*rm2) * rm1
    end do
    idum = 1
  end if

  ix1 = mod(ia1*ix1 + ic1, m1)
  ix2 = mod(ia2*ix2 + ic2, m2)
  ix3 = mod(ia3*ix3 + ic3, m3)
  j   = 1 + (97*ix3) / m3
  if (j > 97 .or. j < 1) j = 1
  ran1 = r(j)
  r(j) = (dble(ix1) + dble(ix2)*rm2) * rm1

end function ran1


! --------------------------------------------------------------------
real(8) function gasdev(idum)
  ! Gaussian random number generator (mean=0, std=1).
  ! Adapted from Numerical Recipes (Press et al.).
  implicit none
  integer, intent(inout) :: idum

  real(8), save :: gset
  integer, save :: iset
  data iset / 0 /

  real(8) :: v1, v2, r, fac

  interface
    real(8) function ran1(idum)
      integer, intent(inout) :: idum
    end function ran1
  end interface

  if (iset == 0) then
1   v1 = 2.0d0*ran1(idum) - 1.0d0
    v2 = 2.0d0*ran1(idum) - 1.0d0
    r  = v1**2 + v2**2
    if (r >= 1.0d0) go to 1
    fac    = sqrt(-2.0d0 * log(r) / r)
    gset   = v1 * fac
    gasdev = v2 * fac
    iset   = 1
  else
    gasdev = gset
    iset   = 0
  end if

end function gasdev
