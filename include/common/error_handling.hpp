/*

---

# Step 0: CUDA Error Handling & The `CUDA_CHECK` Macro

### 1. The Core Problem: Why We Need This
In Python, if an error happens (e.g., GPU runs out of VRAM), Python immediately
halts and gives you a clear error message with a line number:
```python
# Python halts nicely:
torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB
```

**In CUDA C++, this does NOT happen.**
In CUDA C++, functions like `cudaMalloc` or `cudaMemcpy` do **not** raise
exceptions. Instead:
- Almost every CUDA function returns an integer code.
- If it succeeded, it returns `0` (which is named `cudaSuccess`).
- If it failed (e.g. out of memory, invalid pointer), it returns an error number
like `2`.

If you do not check this return value:
The function fails silently, your pointer remains `nullptr` or garbage, and 10
lines later your program suddenly crashes with:
```text
Segmentation fault (core dumped)
```
...with **zero** indication of which file, function, or line caused it!

To prevent spending hours debugging blind crashes, our very first task is to
create a macro called **`CUDA_CHECK`** that wraps every CUDA call. If a call
fails, it immediately catches it, prints the exact file name, line number, and
human-readable explanation, and halts cleanly.

---

### 2. Deconstructing the Concepts & Keywords

Before typing, let's understand every piece that goes into `error_handling.hpp`:

#### A. `#pragma once`
- **What it is:** A preprocessor directive at the top of a header file.
- **Why we need it:** If five different `.cpp` files include
`error_handling.hpp`, `#pragma once` tells the compiler: *"Only read and compile
this file once. Do not duplicate it."* Without it, you get "redefinition of..."
compiler errors.

#### B. `<cuda_runtime.h>`
- **What it is:** The official NVIDIA CUDA header file.
- **What it gives us:** It defines the type `cudaError_t`, the constant
`cudaSuccess`, and error reporting functions like `cudaGetErrorString()`.

#### C. What is `cudaError_t`?
- It is an enum (a named integer type).
- If a function returns `cudaSuccess`, everything worked.
- If it returns anything else, an error occurred.

#### D. What is `cudaGetErrorString(status)`?
- A built-in CUDA function that takes an error number (like `2`) and converts it
into human-readable English text (like `"out of memory"`).

#### E. What are `__FILE__` and `__LINE__`?
- These are built-in C++ compiler macros.
- When compiled, `__FILE__` is automatically replaced with the file name (e.g.
`"error_handling.hpp"`).
- `__LINE__` is automatically replaced with the integer line number where the
error occurred (e.g. `42`).

#### F. Why a Macro (`#define CUDA_CHECK(call)`) instead of a normal function?
If we wrote a normal function:
```cpp
void check(cudaError_t status) { ... }
```
Then `__FILE__` and `__LINE__` would always point to the line inside `check()`,
NOT the line where you actually called `cudaMalloc`! A macro pastes the code
right where you call it, capturing the real line number of the failure.

#### G. Why `do { ... } while(0)`?
In C++, if you write a multi-line macro, and someone calls it inside an `if`
statement without curly braces:
```cpp
if (condition)
    CUDA_CHECK(cudaMalloc(...));
else
    doSomethingElse();
```
Without `do { ... } while(0)`, the compiler gets confused by semicolons and the
`else` branch breaks. Wrapping a macro inside `do { ... } while(0)` forces the
entire block to behave as a single safe statement.

---

### 4. Line-by-Line Breakdown of What You Just Typed

1. **`cudaError_t status = (call);`**
   Executes the CUDA function (for example, `cudaMalloc(&ptr, 1024)`) and saves
its return code in a variable named `status`.
2. **`if (status != cudaSuccess)`**
   Checks if the function failed. If `status` is anything other than `0`
(success), we enter the error handler.
3. **`std::ostringstream ss;`**
   A C++ string stream used to cleanly format text by combining strings, file
names, line numbers, and integers.
4. **`ss << "CUDA Error at " << __FILE__ << ":" << __LINE__ ...`**
   Formats the message so it reads:
   `CUDA Error at src/main.cpp:45 - out of memory (code: 2)`
5. **`throw std::runtime_error(ss.str());`**
   Throws a standard C++ exception with our detailed message so your program
halts safely with a full error report instead of silently crashing.
6. **`cudaGetLastError()` in `CUDA_CHECK_LAST()`:**
   When you launch a GPU kernel with `<<<grid, block>>>`, kernels don't return
values. `cudaGetLastError()` asks the CUDA driver: *"Did that kernel launch
succeed, or was there an illegal memory address or invalid block dimension?"*

----
*/

#pragma once

#include <cuda_runtime.h>
#include <iostream>
#include <sstream>
#include <string>
#include <stdexcept>

/**
 * @brief Macro that wraps CUDA runtime API calls.
 * If the call does not return cudaSuccess, throws a runtime_error
 * with the exact file, line number, error code, and error description.
 */

 #define CUDA_CHECK(call)                                                      \
  do {                                                                         \
    cudaError_t status = (call);                                               \
    if (status != cudaSuccess) {                                               \
      std::ostringstream ss;                                                   \
      ss << "CUDA Error at " << __FILE__ << ":" << __LINE__ << " - "           \
         << cudaGetErrorString(status) << " (code: " << status << ")";         \
      throw std::runtime_error(ss.str());                                      \
    }                                                                          \
  } while (0)

/**
 * @brief Checks the last kernel launch error.
 */
#define CUDA_CHECK_LAST()                                                      \
  do {                                                                         \
    cudaError_t status = cudaGetLastError();                                   \
    if (status != cudaSuccess) {                                               \
      std::ostringstream ss;                                                   \
      ss << "CUDA Kernel Launch Error at " << __FILE__ << ":" << __LINE__      \
         << " - " << cudaGetErrorString(status) << " (code: " << status        \
         << ")";                                                               \
      throw std::runtime_error(ss.str());                                      \
    }                                                                          \
  } while (0)
