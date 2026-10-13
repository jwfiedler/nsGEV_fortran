project('nsgevf', 'c', 'fortran',
  version: '0.1.0',
  meson_version: '>=1.1.0',
)

py = import('python').find_installation(pure: false)

np_inc = run_command(py, '-c',
  'import numpy; print(numpy.get_include())',
  check: true).stdout().strip()

f2py_inc = run_command(py, '-c',
  'import numpy.f2py, pathlib; print(pathlib.Path(numpy.f2py.__file__).parent / "src")',
  check: true).stdout().strip()

fortranobject_c = f2py_inc / 'fortranobject.c'

# f2py generates the C wrapper for the run_sceua entry point
f2py_gen = custom_target('_sceua_f2py',
  input:  ['nsgevf/fortran/run_sceua.f90'],
  output: ['_sceuamodule.c', '_sceua-f2pywrappers.f'],
  command: [py, '-m', 'numpy.f2py', '@INPUT@',
            '--lower', '-m', '_sceua'],
  build_by_default: true,
)

# Install pure Python source files alongside the extension
py.install_sources(
  [
    'nsgevf/__init__.py',
    'nsgevf/core.py',
    'nsgevf/stats.py',
    'nsgevf/io.py',
    'nsgevf/correlation.py',
    'nsgevf/optimization.py',
    'nsgevf/models.py',
    'nsgevf/plotting.py',
    'nsgevf/runGEVsceua.py',
    'nsgevf/analysis.py',
    'nsgevf/blocks.py',
    'nsgevf/tsunami_detect.py',
  ],
  subdir: 'nsgevf',
)

# macOS with Anaconda Python needs the system linker (anaconda's ld is too old for
# the macOS 14+ SDK) and -Wl,-all_load to pull in all f2py runtime symbols.
# Linux and Windows use standard flags.
if host_machine.system() == 'darwin'
  platform_fort_args = ['-B/Library/Developer/CommandLineTools/usr/bin']
  platform_c_args    = ['-B/Library/Developer/CommandLineTools/usr/bin']
  platform_link_args = ['-B/Library/Developer/CommandLineTools/usr/bin',
                        '-Wl,-all_load']
elif host_machine.system() == 'windows'
  platform_fort_args = []
  platform_c_args    = []
  platform_link_args = ['-Wl,--allow-multiple-definition']
else  # linux
  platform_fort_args = []
  platform_c_args    = []
  platform_link_args = [] # ['-Wl,--whole-archive', '-Wl,--allow-multiple-definition']
endif

py.extension_module('_sceua',
  sources: [
    fortranobject_c,          # f2py runtime (must be compiled in)
    'nsgevf/fortran/gev_module.f90',
    'nsgevf/fortran/likelihood.f90',
    'nsgevf/fortran/hessian.f90',
    'nsgevf/fortran/sceua.f90',
    'nsgevf/fortran/run_sceua.f90',
    f2py_gen,
  ],
  include_directories: [np_inc, f2py_inc],
  fortran_args: ['-O3', '-ffast-math', '-fno-second-underscore'] + platform_fort_args,
  c_args: platform_c_args,
  link_args: platform_link_args,
  install: true,
  subdir: 'nsgevf',
)
