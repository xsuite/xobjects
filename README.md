# Xobjects

Xobjects is a low-level Python package for defining structured data that can be
stored in CPU or GPU memory and accessed from generated C APIs. It is used by
the Xsuite ecosystem as the memory, serialization, and kernel-compilation layer,
but it can also be used directly when a project needs the same data layout from
Python and from compiled CPU, CUDA, or OpenCL code.

The main building blocks are:

- contexts, which select the execution and memory backend;
- buffers, which own memory allocated by a context;
- xobject data types, which describe the binary layout of scalars, arrays,
  structures, strings, and references;
- kernels, which bind C-like source code to typed Python callables.

## Installation

```bash
python -m pip install xobjects
```

For local development:

```bash
git clone https://github.com/xsuite/xobjects.git
cd xobjects
python -m pip install -e ".[tests]"
```

GPU contexts require their corresponding runtime packages and drivers:

- `ContextCpu` uses NumPy arrays and CFFI-compiled CPU kernels.
- `ContextCupy` uses CuPy arrays and CUDA kernels.
- `ContextPyopencl` uses PyOpenCL arrays and OpenCL kernels.

OpenMP support for CPU kernels requires an OpenMP-capable compiler and runtime
to be installed in the environment.


## Development

Run the test suite with:

```bash
pytest tests
```

Some tests and examples need optional GPU dependencies or a configured GPU
runtime. CPU-only development can still run the regular test subset that does
not require those contexts. Which tests are run is specified by the `XOBJECTS_TEST_CONTEXTS` flag. By default all contexts supported by the system are used, but this can be narrowed down, e.g. only the CPU serial and OpenMP tests will be run if `XOBJECTS_TEST_CONTEXTS=ContextCpu;ContextCpu:auto` is set.

## Contributing

The project uses Black for Python formatting and provides a pre-commit
configuration. Install the pre-commit hooks before committing:

```bash
pip install pre-commit
pre-commit install
```

This will run formatting hooks on every commit.


## Contexts and Buffers

A context represents where data lives and where kernels execute. A buffer is a
memory allocation owned by a context. Xobjects can allocate a new buffer
implicitly, or they can be placed explicitly in an existing buffer so that
several objects share one memory range.

```python
import xobjects as xo

ctx = xo.ContextCpu()
buffer = ctx.new_buffer(capacity=1024)

class Point(xo.Struct):
    x = xo.Float64
    y = xo.Float64

p1 = Point(x=1.0, y=2.0, _context=ctx)   # new buffer on ctx
p2 = Point(x=3.0, y=4.0, _buffer=buffer) # explicit buffer

print(p1._context)
print(p2._buffer is buffer)
```

If no `_context` or `_buffer` is supplied, Xobjects uses the default CPU
context. Passing `_context` creates a new buffer in that context. Passing
`_buffer` places the object in that buffer. Passing `_offset` is supported for
advanced use, but it must be used carefully because overlapping allocations can
corrupt objects in the same buffer.

Context arrays can be converted to and from NumPy arrays through the context:

```python
import numpy as np
import xobjects as xo

ctx = xo.ContextCpu()
host = np.arange(8, dtype=np.float64)

on_context = ctx.nparray_to_context_array(host)
back_on_host = ctx.nparray_from_context_array(on_context)
```

On GPU contexts, array attributes expose NumPy-like GPU arrays. Some NumPy
operations require an explicit copy back to host memory with
`nparray_from_context_array`.

`ContextCpu` can compile kernels with OpenMP support when it is created with
`omp_num_threads` different from `0`:

```python
import xobjects as xo

ctx = xo.ContextCpu(omp_num_threads="auto") # let OpenMP choose the thread count
ctx = xo.ContextCpu(omp_num_threads=4)      # use four OpenMP threads
ctx = xo.ContextCpu(omp_num_threads=0)      # serial CPU execution
```

## Defining Data

Xobjects data types describe a stable binary layout. The same definition drives
Python accessors, buffer allocation, serialization helpers, and generated C
accessors.

### Scalars

Scalar types wrap fixed-width NumPy dtypes and C types:

- floating point: `Float64`, `Float32`;
- signed integers: `Int64`, `Int32`, `Int16`, `Int8`;
- unsigned integers: `UInt64`, `UInt32`, `UInt16`, `UInt8`.

```python
import xobjects as xo

value = xo.Float64(3.5)
index = xo.Int64(7)
```

### Arrays

Arrays are declared by indexing an item type:

```python
import xobjects as xo

Vector = xo.Float64[3]   # fixed-length array
Series = xo.Float64[:]   # one dynamic dimension
Matrix = xo.Float64[:, 3]

v = Vector([1.0, 2.0, 3.0])
s = Series([0.0, 1.0, 2.0, 3.0])
m = Matrix([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
```

Arrays can contain scalars, structs, strings, and references. Fixed-size arrays
have a static footprint; dynamic arrays store size and layout metadata in the
buffer before their data.

### Structs

`Struct` classes define named fields stored together in one xobject.

```python
import xobjects as xo

class Particle(xo.Struct):
    x = xo.Float64
    px = xo.Float64
    state = xo.Int64

particle = Particle(x=1.0, px=0.01, state=1)
particle.x += 0.5
```

Fields can be scalars, arrays, nested structs, strings, `Ref` values, or
`UnionRef` values. Dynamic fields are stored through offsets inside the same
buffer-backed object.

### Hybrid Classes

`HybridClass` is a convenience layer for user-facing Python classes that keep
regular Python methods and attributes while storing selected fields in an
underlying xobject. The C-visible fields are declared in `_xofields`.

```python
import xobjects as xo

class Record(xo.HybridClass):
    _xofields = {
        "value": xo.Float64,
        "samples": xo.Float64[:],
    }

    def add_offset(self, offset):
        self.value += offset

record = Record(value=1.5, samples=[0.0, 1.0, 2.0])
record.add_offset(0.5)

print(record.value)
print(record._xobject.samples)
```

The attributes listed in `_xofields` are backed by the same memory as
`record._xobject`. Array fields are exposed as NumPy or NumPy-like arrays on the
owning context.

### Strings and References

`String` stores a null-terminated variable-length string. `Ref(T)` stores a
reference to another object of type `T` in the same buffer. `UnionRef` stores a
reference that can point to one of several declared xobject types.

References are useful when multiple objects need to share data without copying
it. They must refer to objects in the same buffer because the stored value is a
relative offset.

## The C Programming Model

Every xobject type can generate C declarations and accessor functions for its
buffer layout. This lets kernel code read and write fields without hard-coding
offsets.

```python
import xobjects as xo

class Point(xo.Struct):
    x = xo.Float64
    y = xo.Float64

print(Point._gen_c_api().source)
```

The generated API includes functions such as:

```c
double Point_get_x(const Point obj);
void Point_set_x(Point obj, double value);
double* Point_getp_x(Point obj);
```

For array fields, the generated API also includes length, getter, setter, and
pointer helpers. For references and unions, it includes helpers that recover the
referenced object and type information.

Handwritten C code should use the generated accessors instead of assuming a
particular byte layout. That keeps the source portable across CPU, CUDA, and
OpenCL backends and across static or dynamic field layouts.

Xobjects provides portability macros through `xobjects/headers/common.h`, for
example `GPUFUN`, `GPUKERN`, `GPUGLMEM`, and `RESTRICT`.

## Defining Kernels

A kernel is a compiled function registered on a context. Its source is C-like
code and its Python-side signature is described with `xo.Kernel` and `xo.Arg`.
Xobjects uses the signature to generate the required type API, compile the
source for the selected backend, and expose the result through `context.kernels`.

```python
import numpy as np
import xobjects as xo

ctx = xo.ContextCpu()

source = r"""
GPUKERN
void scale_and_add(const int32_t n,
                   const double a,
                   GPUGLMEM const double* x,
                   GPUGLMEM double* y)
{
    VECTORIZE_OVER(i, n)
        y[i] = a * x[i] + y[i];
    END_VECTORIZE
}
"""

kernels = {
    "scale_and_add": xo.Kernel(
        args=[
            xo.Arg(xo.Int32, name="n"),
            xo.Arg(xo.Float64, name="a"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="x"),
            xo.Arg(xo.Float64, pointer=True, name="y"),
        ],
        n_threads="n",
    )
}

ctx.add_kernels(
    sources=[source],
    kernels=kernels,
    extra_headers=['#include "xobjects/headers/common.h"'],
)

x = ctx.nparray_to_context_array(np.arange(5, dtype=np.float64))
y = ctx.nparray_to_context_array(np.ones(5, dtype=np.float64))

ctx.kernels.scale_and_add(n=len(x), a=2.0, x=x, y=y)
print(ctx.nparray_from_context_array(y))
```

Kernels can also take xobject structs or arrays as arguments:

```python
import xobjects as xo

class Point(xo.Struct):
    x = xo.Float64
    y = xo.Float64

source = r"""
GPUFUN
double norm2(Point p)
{
    return Point_get_x(p) * Point_get_x(p)
         + Point_get_y(p) * Point_get_y(p);
}
"""

kernels = {
    "norm2": xo.Kernel(
        args=[xo.Arg(Point, name="p")],
        ret=xo.Arg(xo.Float64),
    )
}

ctx = xo.ContextCpu()
ctx.add_kernels(
    sources=[source],
    kernels=kernels,
    extra_headers=['#include "xobjects/headers/common.h"'],
)

point = Point(x=3.0, y=4.0, _context=ctx)
print(ctx.kernels.norm2(p=point))
```

For reusable classes, kernel descriptions can be attached to a `Struct` or
`HybridClass` through `_kernels` and compiled with `compile_kernels()`.

Loops written with `VECTORIZE_OVER` use the execution policy of the selected
context. On a serial CPU context they become regular `for` loops. On an OpenMP
CPU context they become OpenMP parallel loops. On GPU contexts they map to the
backend thread index.

## Moving and Copying

Hybrid objects support moving or copying data across buffers and contexts:

```python
import xobjects as xo

class Item(xo.HybridClass):
    _xofields = {
        "value": xo.Float64,
    }

cpu_item = Item(value=1.0, _context=xo.ContextCpu())

other_cpu_ctx = xo.ContextCpu()
other_item = cpu_item.copy(_context=other_cpu_ctx)
cpu_item.move(_buffer=xo.context_default.new_buffer())
```

Objects with references have stricter rules because references are buffer-local.
When using `Ref` or `UnionRef`, keep the referencing object and the referenced
object in the same buffer.

## Experimental ContextMetal on Apple Silicon

`ContextMetal` extends `ContextCpu`. Buffers remain NumPy-backed. Ordinary
Xobjects C kernels and FFTs run on the CPU. Only an explicitly registered
`add_metal_kernel` map can use the GPU. There is no C-to-Metal translator.
An Xtrack installation needs its own adapter to offload tracking.

Run the standalone example from the Xobjects checkout. The first command
requires only the usual CPU build environment. The second requires native
arm64 Python, macOS with Xcode command line tools, a Metal device, and a
working OpenMP compiler. Use `--threads 0` for a serial CPU worker.

```sh
python examples/metal.py
python examples/metal.py --fetch --threads 12 --fraction 0.3
```

The example shows the contract for trusted C/MSL kernel bodies. By default, each invocation
owns index `i` of equally sized, contiguous, non-overlapping 1D NumPy arrays.
Read-only vectors listed in `shared` can have a different size and are visible
in full to each invocation. Use `xo_int` for signed 64-bit integers. For real
numbers use `xo_real` and ordinary arithmetic, comparisons, and compound
assignments (`+=`, `-=`, `*=`, `/=`). On CPU, `xo_real` is a double with
contraction disabled. On Metal it wraps the binary64 bits and overloads
these operations using VF64. Write integer constants directly, as in
`x[i] = 1 / (1 + x[i] * x[i])`. Signed and unsigned 32-bit and 64-bit
integers convert to binary64 on Metal. A raw IEEE bit pattern must instead
go through `xo_value(bits)`.

Keep at least one operand real when dividing. For example, `x[i] / 2` halves
a coordinate, while `1 / 2` is integer division and gives zero. Metal rounds
floating literals to binary32 before conversion, so `xo_real` rejects them.
For a fixed decimal use `XO_CONST(0.1)` or `XO_CONST(-2.5e-6)`. The host
preprocessor expands includes and macros first, then converts the marked
decimal to its binary64 bits before Metal sees it. The CPU uses the original
C literal. Supply one unsuffixed decimal, with an optional sign. Write
`XO_CONST(0.1) * x`, not `XO_CONST(0.1 * x)`. Pass values that vary between
calls as Float64 arguments. Use unqualified maths
functions such as `sin(phase[i])` with real arguments. The second argument
of `ldexp` and `scalbn` is an integer.

| Group | Functions available in a Metal map |
| --- | --- |
| Arithmetic | `sqrt`, `fma`, `fabs`, `copysign`, `fmin`, `fmax`, `hypot`, `fmod`, `remainder`, `ldexp`, `scalbn` |
| Tests and rounding | `isfinite`, `isinf`, `isnan`, `signbit`, `ceil`, `floor`, `round`, `trunc`, `rint`, `nearbyint` |
| Trigonometry | `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2` |
| Powers and logarithms | `pow`, `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p` |
| Hyperbolic and error functions | `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `erf`, `erfc` |

Both halves of a map evaluate the same transcendental approximations from
[the maths headers](xobjects/headers/metal/). Metal uses overloads. The
generated C code redirects these names only within the map and its preamble.
Ordinary CPU kernels continue to use the platform maths library. The shared
functions assume round-to-nearest, ties-to-even. They do not promise correct
rounding, identical results to the platform library, or support for `errno`
and floating-point exceptions. Domain errors can produce different NaN bits
on the two devices, which the strict verifier will report.

`preamble` accepts declarations and includes shared by the two targets.
For Metal, the host C++ preprocessor resolves project headers from
`include_dirs` with `XO_CONTEXT_METAL` defined. `XO_THREAD` and `XO_GLOBAL`
select thread and device address spaces on Metal and expand to nothing
on CPU. With `cpu_block_size` greater than one, implement the whole interval
`[i, xo_end)` in the map body. On Metal, each thread still owns one index.
The caller is responsible for respecting the map contract and array bounds.

- `gpu_fraction=0` runs the map on CPU. With a positive fraction Metal takes
  a prefix, the CPU takes the suffix, and the call waits for completion.
  `1` assigns the entire map to Metal. The bridge copies arrays to reusable
  shared Metal buffers and copies outputs back on every invocation.
- `gpu_fraction="auto"` estimates the split from separate full-size CPU and
  GPU timings, including GPU staging. It caches the latest problem size,
  thread count, and shared parameter values. It cannot predict contention
  or data-dependent costs. Compare explicit fractions on your own workload.
- By default `verify=True` recomputes every GPU result on the CPU and checks
  all bits, including signed zeros and NaN payloads, before updating outputs.
  A mismatch raises `ArithmeticError`. This is a correctness mode. For timings
  `verify="once"` checks each split on first use and after size, thread count,
  or shared parameter changes. Later inputs may differ and are unchecked.
  A device error propagates. Discard partially updated data after an unchecked
  failure. There is no retry at lower precision.
- `last_execution` reports the latest map or explicit adapter fallback.
  Adapter fallbacks raise by default. Set `allow_cpu_fallback=True` to opt in.
  Ordinary CPU kernels remain available. Use a fresh context when switching
  between serial and OpenMP compilation.

No third-party shaders or Apple SDK files are bundled. Supply `vf64_path`
pointing to a local checkout of
[VF64-metal at 854e76a](https://github.com/Lulzx/VF64-metal/tree/854e76a6a9cd5aefcfdfd3c5913582fe5492ea32)
or opt into in-memory loading with `fetch_vf64=True`. The loader checks
SHA-256 digests of the licence and both shader files. VF64-metal is
BSD-3-Clause and includes Berkeley SoftFloat code. Preserve their copyright,
licence, and disclaimer notices if redistributing source or binaries.
For local hardware tests set `XOBJECTS_VF64_PATH` to the checkout root and run
`python -m pytest -q tests/test_context_metal.py tests/test_metal_math.py`. The same path is used by
the context string `ContextMetal:12,0.3`. There are no automatic downloads.
