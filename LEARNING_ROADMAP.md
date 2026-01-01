# Tinygrad Learning Roadmap

**Goal**: Understand how tinygrad works from the ground up by reading the code yourself.

**Philosophy**: Tinygrad is positioned between PyTorch (complex, production-ready) and micrograd (tiny, educational). It's a real deep learning framework that can run LLaMA and Stable Diffusion, but with extreme simplicity (~6,120 lines of core code).

**Key Insight**: Tinygrad achieves flexibility through **laziness** (operations don't execute until `.realize()` is called, allowing fusion) and **minimalism** (only ~25 low-level ops per backend).

---

## Phase 1: High-Level API (User Perspective)
*Goal: Understand what tinygrad looks like to users*

### Step 1: Quick Start (30 minutes)
**Read:**
- `docs/quickstart.md` - Complete walkthrough
- `examples/beautiful_mnist.py` - Clean, working MNIST example

**Run:**
```bash
python3 examples/beautiful_mnist.py
```

**Questions to verify understanding:**
- What is a Tensor in tinygrad?
- What does "lazy computation" mean? When do operations actually execute?
- How do you define a model in tinygrad? (Hint: no nn.Module!)
- What's the basic training loop structure?

---

### Step 2: Tensor API (2-3 hours)
**Read (in order):**
1. `tinygrad/tensor.py:1-200` - Tensor class definition, basic structure
2. `tinygrad/tensor.py:200-500` - Factory methods (zeros, ones, rand, etc.)
3. `tinygrad/tensor.py:500-1000` - Basic operations (+, *, matmul, reshape, etc.)

**Key concepts to understand:**
- Every Tensor wraps a `LazyBuffer` - this is the key abstraction
- Operations return new Tensors (immutable style)
- `requires_grad` enables autograd
- `.realize()` triggers actual computation
- `.numpy()` converts to numpy and realizes

**Questions:**
- What's stored inside a Tensor object?
- What's the difference between `Tensor([1,2,3])` and `Tensor.rand(3)`?
- When you do `a + b` where a and b are Tensors, what actually happens?
- What's the role of `LazyBuffer`?

---

### Step 3: Autograd & Training (2 hours)
**Read:**
1. `tinygrad/function.py` - The Function base class
2. `tinygrad/tensor.py:1500-2000` - backward() implementation
3. `tinygrad/nn/optim.py` - Optimizers (SGD, Adam)

**Key concepts:**
- Each operation creates a `Function` node in the compute graph
- Functions have `forward()` and `backward()` methods
- `.backward()` walks the graph in reverse, accumulating gradients
- Optimizers just update tensors based on their `.grad`

**Questions:**
- How does tinygrad track the computation graph for backprop?
- Where are gradients stored?
- What's the relationship between Function and Tensor?
- How does `loss.backward()` compute all the gradients?

---

### Step 4: Neural Network Modules (1 hour)
**Read:**
1. `tinygrad/nn/__init__.py` - Layers (Linear, Conv2d, BatchNorm, etc.)
2. `tinygrad/nn/state.py` - Parameter management, saving/loading
3. `examples/gpt2.py` or `examples/llama.py` - See a real model

**Key concepts:**
- No nn.Module! Just classes with Tensors as attributes
- `get_parameters(model)` recursively finds all Tensors
- State is just a dict of Tensor values (safetensors format)

**Questions:**
- How is a Linear layer implemented?
- Why doesn't tinygrad need nn.Module?
- How do you save and load model weights?

---

## Phase 2: The Lazy Computation Engine
*Goal: Understand how operations are deferred and fused*

### Step 5: LazyBuffer Basics (3 hours)
**Read:**
1. `tinygrad/engine/lazy.py` - Complete file (~227 lines)
2. `docs/abstractions2.py` - Visual explanation of the pipeline

**Key concepts:**
- `LazyBuffer` is either a **base** (actual compute) or a **view** (reshape/slice of base)
- Operations build a DAG (directed acyclic graph) of LazyBuffers
- No computation happens until `.schedule()` is called
- Views are free! (just metadata changes, no kernels)

**Questions:**
- What are the two types of LazyBuffer?
- What's stored in a LazyBuffer node?
- How does reshaping work without copying data?
- When does a LazyBuffer DAG actually get executed?

---

### Step 6: The Scheduling Engine (4 hours)
**Read:**
1. `tinygrad/engine/schedule.py` - Creates the execution plan (~459 lines)
2. `tinygrad/engine/realize.py` - Lowers schedule to executable code (~217 lines)

**Key concepts:**
- `create_schedule()` converts LazyBuffer DAG → list of `ScheduleItem`s
- Each ScheduleItem = one kernel to run
- Scheduler analyzes dependencies, groups operations into kernels
- Output: ordered list of kernel executions

**Run with debug:**
```bash
DEBUG=3 python3 -c "from tinygrad import Tensor; a=Tensor([1,2,3]); b=Tensor([4,5,6]); c=(a+b)*2; c.realize()"
```

**Questions:**
- What is a ScheduleItem?
- How does the scheduler decide what operations to fuse?
- What's the role of `realize.py`?
- Why does tinygrad schedule lazily instead of eagerly like PyTorch?

---

## Phase 3: Code Generation & Kernels
*Goal: Understand how high-level ops become low-level code*

### Step 7: UOps - The Universal IR (3 hours)
**Read:**
1. `tinygrad/ops.py` - The Ops enum and UOp class (~1,183 lines)
2. `tinygrad/codegen/uopgraph.py` - UOp graph operations

**Key concepts:**
- UOp = "Unified Operation" - the lowest-level IR
- ~25 fundamental ops: LOAD, STORE, ALU, CONST, BARRIER, etc.
- UOps form a graph that represents the computation
- Backend-agnostic representation

**Questions:**
- What's the difference between `Ops` (high-level) and `UOp` (low-level)?
- What are the ~25 fundamental UOps?
- How is a matmul represented as UOps?
- Why does tinygrad use UOps instead of generating code directly?

---

### Step 8: Kernel Generation (4-5 hours)
**Read:**
1. `tinygrad/codegen/kernel.py:1-500` - Kernel class basics
2. `tinygrad/codegen/linearize.py` - Converts to loop nests

**Key concepts:**
- Kernel takes AST (high-level ops) and produces UOp graph
- Applies optimizations: loop fusion, memory coalescing, tensor cores
- Different optimization strategies via BEAM search (optional)

**This is complex! Focus on:**
- How does a Kernel get created?
- What optimizations are applied?
- What's the output of the kernel generation phase?

**Questions:**
- What's the input and output of the Kernel class?
- What are some optimizations the kernel applies?
- What's BEAM search and why is it used?

---

### Step 9: Renderers - Backend Code Generation (2 hours)
**Read:**
1. `tinygrad/renderer/cstyle.py` - C/C++ code generation
2. `tinygrad/renderer/ptx.py` - NVIDIA PTX generation (if interested in GPU)

**Key concepts:**
- Renderers convert UOp graph → executable code string
- Each backend has a renderer (C, PTX, LLVM IR, WGSL, etc.)
- Renderer is mostly a "printer" - just emits syntax

**Questions:**
- What does a renderer do?
- How does the C renderer differ from the PTX renderer?
- What's the input to a renderer?

---

## Phase 4: Device Backends & Execution
*Goal: Understand how code runs on actual hardware*

### Step 10: Device Abstraction (2 hours)
**Read:**
1. `tinygrad/device.py` - Device and Buffer classes
2. Pick one backend: `tinygrad/runtime/ops_clang.py` (simplest) or `tinygrad/runtime/ops_cuda.py`

**Key concepts:**
- Device manages hardware (GPU, CPU, etc.)
- Buffer is a chunk of memory on a device
- Each backend implements ~25 ops: ALLOCATE, COPY, EXEC, etc.
- Backends are plugins - dynamically loaded

**Questions:**
- What's the difference between Device and Buffer?
- What operations must a backend implement?
- How does tinygrad find and load the right backend?
- How is memory managed?

---

### Step 11: Shape Tracking (3 hours)
**Read:**
1. `tinygrad/shape/shapetracker.py` - Tracks tensor shapes through operations
2. `tinygrad/shape/view.py` - View operations

**Key concepts:**
- ShapeTracker manages shape, strides, offsets without moving data
- Enables zero-copy reshapes, transposes, slices
- Critical for performance

**Questions:**
- How does transpose work without copying data?
- What's a View?
- How does ShapeTracker track multiple views?

---

## Phase 5: Advanced Topics

### Step 12: JIT Compilation (2 hours)
**Read:**
- `tinygrad/engine/jit.py` - TinyJit and GraphRunner

**Key concepts:**
- JIT captures the compute graph on first run
- Subsequent runs replay the cached graph (faster)
- Requires fixed input shapes

---

### Step 13: Multi-GPU (2 hours)
**Read:**
- `tinygrad/multi.py` - Sharding and multi-device support

**Key concepts:**
- Tensors can be sharded across devices
- AllReduce for gradient synchronization

---

### Step 14: Dtype System (1 hour)
**Read:**
- `tinygrad/dtype.py` - Complete dtype system

---

## Phase 6: Practical Exploration

### Step 15: Run Real Models
**Try these examples:**
```bash
python3 examples/gpt2.py
python3 examples/stable_diffusion.py
python3 examples/llama.py
```

### Step 16: Read Tests
**Browse:**
- `test/test_ops.py` - Operation correctness
- `test/test_nn.py` - Neural network layers
- `test/test_schedule.py` - Scheduling logic

---

## Key Files Reference

| Component | File | Lines | Priority |
|-----------|------|-------|----------|
| **User API** | tensor.py | 3,794 | ⭐⭐⭐⭐⭐ |
| **Lazy Execution** | engine/lazy.py | 227 | ⭐⭐⭐⭐⭐ |
| **Scheduling** | engine/schedule.py | 459 | ⭐⭐⭐⭐⭐ |
| **Operations** | ops.py | 1,183 | ⭐⭐⭐⭐ |
| **Autograd** | function.py | 212 | ⭐⭐⭐⭐ |
| **Code Generation** | codegen/kernel.py | 45,345 | ⭐⭐⭐ |
| **Backend** | device.py | 229 | ⭐⭐⭐⭐ |
| **Rendering** | renderer/cstyle.py | 431 | ⭐⭐⭐ |
| **Runtime** | runtime/ops_*.py | varies | ⭐⭐⭐ |
| **Shape Tracking** | shape/shapetracker.py | 6,007 | ⭐⭐⭐ |
| **Neural Networks** | nn/__init__.py | ~500 | ⭐⭐⭐⭐ |

---

## Debugging Tips

**See what kernels are generated:**
```bash
DEBUG=3 python3 your_script.py
```

**See the actual generated code:**
```bash
DEBUG=4 python3 your_script.py
```

**Visualize the computation graph:**
```bash
VIZ=1 python3 your_script.py
```

**Check which device is being used:**
```bash
python3 -c "from tinygrad import Device; print(Device.DEFAULT)"
```

---

## Mental Model

```
┌─────────────────────────────────────────────────────┐
│ USER CODE: a = Tensor([1,2,3]); b = a * 2           │
└─────────────────────┬───────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────┐
│ TENSOR API: Creates LazyBuffer DAG (no execution)   │
└─────────────────────┬───────────────────────────────┘
                      ↓ .realize() or .backward()
┌─────────────────────────────────────────────────────┐
│ SCHEDULER: Analyzes DAG → List of ScheduleItems     │
└─────────────────────┬───────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────┐
│ KERNEL: Builds optimized kernel from ScheduleItem   │
└─────────────────────┬───────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────┐
│ RENDERER: Converts UOps → Backend Code (C/PTX/etc)  │
└─────────────────────┬───────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────────┐
│ DEVICE/BUFFER: Compiles & executes on hardware      │
└─────────────────────────────────────────────────────┘
```

---

## Questions to Guide Your Learning

As you read each file, ask yourself:

1. **What problem does this solve?**
2. **What are the inputs and outputs?**
3. **How does it interact with other components?**
4. **Why is it designed this way?**
5. **What would happen if this didn't exist?**

---

## Getting Help

- Ask me questions as you read! I'm here to verify your understanding.
- Check the `#learn-tinygrad` channel on [Discord](https://discord.gg/beYbxwxVdx)
- Read the tests to see how things are used: `test/test_*.py`
- Run examples with DEBUG flags to see what's happening

---

**Next Step**: Start with Phase 1, Step 1. Read `docs/quickstart.md` and run `examples/beautiful_mnist.py`. Then come back with questions!
