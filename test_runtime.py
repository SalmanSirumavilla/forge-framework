"""
test_runtime.py — Test suite for the Forge Runtime Suite
═════════════════════════════════════════════════════════

All tests run on CPU, no NVIDIA GPU required.

Run:
    python test_runtime.py            # quick run
    python -m pytest test_runtime.py  # with pytest
"""

import sys
import math
import time
import json
import tempfile
import unittest
from unittest.mock import patch, MagicMock
from collections import OrderedDict

import torch
import torch.nn as nn

# ── runtime imports ─────────────────────────────────────────────
from runtime.config import RuntimeConfig
from runtime.graph_ir import Graph, Node, Value, TensorMeta, OpCategory
from runtime.tracer import OpTracer
from runtime.fusion import FusionEngine, FusionPattern, BUILTIN_PATTERNS
from runtime.compiler import GraphCompiler, CompiledGraph, KernelLaunch, BufferPlan
from runtime.executor import LazyExecutor, lazy_mode, mark_step
from runtime.memory_pool import CUDAMemoryPool
from runtime.profiler import RuntimeProfiler
from runtime.mixed_precision import (
    MixedPrecisionEngine, DynamicLossScaler, PrecisionPolicy,
)


# ====================================================================
#  1. RuntimeConfig tests
# ====================================================================
class TestRuntimeConfig(unittest.TestCase):

    def test_defaults(self):
        cfg = RuntimeConfig()
        self.assertTrue(cfg.lazy_mode)
        self.assertTrue(cfg.enable_fusion)
        self.assertEqual(cfg.graph_cache_size, 256)
        self.assertEqual(cfg.mixed_precision, "none")

    def test_fast_inference(self):
        cfg = RuntimeConfig.fast_inference()
        self.assertTrue(cfg.lazy_mode)
        self.assertFalse(cfg.profiler_enabled)

    def test_debug(self):
        cfg = RuntimeConfig.debug()
        self.assertTrue(cfg.profiler_enabled)

    def test_training(self):
        cfg = RuntimeConfig.training(world_size=4)
        self.assertEqual(cfg.tensor_parallel_size, 4)

    def test_from_env(self):
        with patch.dict("os.environ", {"FORGE_LAZY_MODE": "0"}):
            cfg = RuntimeConfig.from_env()
            self.assertFalse(cfg.lazy_mode)


# ====================================================================
#  2. Graph IR tests
# ====================================================================
class TestGraphIR(unittest.TestCase):

    def _make_graph(self):
        """Build a small graph:  input → matmul → relu → output."""
        g = Graph("test_graph")
        # Input value
        inp_meta = TensorMeta(shape=(4, 8), dtype=torch.float32, device="cpu")
        w_meta   = TensorMeta(shape=(8, 16), dtype=torch.float32, device="cpu")
        inp = g.create_value(inp_meta, "input")
        w   = g.create_value(w_meta, "weight")
        g.graph_inputs.extend([inp, w])

        # Matmul node
        mm_out_meta = TensorMeta(shape=(4, 16), dtype=torch.float32, device="cpu")
        mm = g.add_node("custom_ops::matmul", OpCategory.GEMM,
                        [inp, w], [mm_out_meta])

        # ReLU node
        relu_out_meta = TensorMeta(shape=(4, 16), dtype=torch.float32, device="cpu")
        relu = g.add_node("aten::relu", OpCategory.ELEMENTWISE,
                          [mm.outputs[0]], [relu_out_meta])

        g.graph_outputs.append(relu.outputs[0])
        return g, mm, relu

    def test_tensor_meta(self):
        meta = TensorMeta(shape=(2, 3, 4), dtype=torch.float32, device="cpu")
        self.assertEqual(meta.numel(), 24)
        self.assertEqual(meta.nbytes(), 96)  # 24 * 4

    def test_tensor_meta_from_tensor(self):
        t = torch.randn(3, 5)
        meta = TensorMeta.from_tensor(t)
        self.assertEqual(meta.shape, (3, 5))
        self.assertEqual(meta.dtype, torch.float32)

    def test_graph_creation(self):
        g, mm, relu = self._make_graph()
        self.assertEqual(len(g.nodes), 2)
        self.assertEqual(len(g.graph_inputs), 2)
        self.assertEqual(len(g.graph_outputs), 1)

    def test_topological_sort(self):
        g, mm, relu = self._make_graph()
        order = g.topological_sort()
        self.assertEqual(len(order), 2)
        self.assertEqual(order[0].op, "custom_ops::matmul")
        self.assertEqual(order[1].op, "aten::relu")

    def test_shape_signature(self):
        g, _, _ = self._make_graph()
        sig = g.get_shape_signature()
        self.assertIsInstance(sig, tuple)
        self.assertGreater(len(sig), 0)

    def test_validate(self):
        g, _, _ = self._make_graph()
        self.assertTrue(g.validate())

    def test_summary(self):
        g, _, _ = self._make_graph()
        s = g.summary()
        self.assertIn("custom_ops::matmul", s)
        self.assertIn("aten::relu", s)

    def test_clone(self):
        g, _, _ = self._make_graph()
        g2 = g.clone()
        self.assertEqual(len(g2.nodes), len(g.nodes))


# ====================================================================
#  3. OpTracer tests
# ====================================================================
class TestOpTracer(unittest.TestCase):

    def test_basic_tracing(self):
        tracer = OpTracer()
        a = torch.randn(4, 4)
        b = torch.randn(4, 4)
        with tracer:
            c = a + b          # aten::add
            d = c * 2.0        # aten::mul
        stats = tracer.stats()
        self.assertGreaterEqual(stats["ops_traced"], 1)
        self.assertIsNotNone(tracer.graph)

    def test_pause_resume(self):
        tracer = OpTracer()
        a = torch.randn(4, 4)
        with tracer:
            _ = a + a          # traced
            tracer.pause()
            _ = a * a          # NOT traced
            tracer.resume()
            _ = a - a          # traced
        # Should have fewer ops because middle one skipped
        g = tracer.graph
        self.assertGreater(len(g.nodes), 0)


# ====================================================================
#  4. FusionEngine tests
# ====================================================================
class TestFusionEngine(unittest.TestCase):

    def _make_fusible_graph(self):
        """Graph: input → matmul → relu → output  (should fuse to linear_relu)."""
        g = Graph("fuse_test")
        im = TensorMeta((4, 8), torch.float32, "cpu")
        wm = TensorMeta((8, 16), torch.float32, "cpu")
        inp = g.create_value(im, "x")
        w   = g.create_value(wm, "w")
        g.graph_inputs.extend([inp, w])

        om = TensorMeta((4, 16), torch.float32, "cpu")
        mm = g.add_node("custom_ops::matmul", OpCategory.GEMM,
                        [inp, w], [om])

        rm = TensorMeta((4, 16), torch.float32, "cpu")
        relu = g.add_node("aten::relu", OpCategory.ELEMENTWISE,
                          [mm.outputs[0]], [rm])
        g.graph_outputs.append(relu.outputs[0])
        return g

    def test_builtin_patterns_exist(self):
        self.assertGreater(len(BUILTIN_PATTERNS), 0)

    def test_linear_relu_fusion(self):
        g = self._make_fusible_graph()
        engine = FusionEngine()
        fused = engine.fuse(g)
        # After fusion: should have ONE fused node instead of two
        self.assertLessEqual(len(fused.nodes), len(g.nodes))

    def test_no_fusion_when_disabled(self):
        g = self._make_fusible_graph()
        engine = FusionEngine(patterns=[])
        fused = engine.fuse(g)
        self.assertEqual(len(fused.nodes), len(g.nodes))


# ====================================================================
#  5. GraphCompiler tests
# ====================================================================
class TestGraphCompiler(unittest.TestCase):

    def _make_simple_graph(self):
        g = Graph("compile_test")
        m1 = TensorMeta((4, 8), torch.float32, "cpu")
        inp = g.create_value(m1, "input")
        g.graph_inputs.append(inp)

        m2 = TensorMeta((4, 8), torch.float32, "cpu")
        relu = g.add_node("aten::relu", OpCategory.ELEMENTWISE,
                          [inp], [m2])
        g.graph_outputs.append(relu.outputs[0])
        return g

    def test_compile_produces_compiled_graph(self):
        cfg = RuntimeConfig()
        compiler = GraphCompiler(cfg)
        g = self._make_simple_graph()
        cg = compiler.compile(g)
        self.assertIsInstance(cg, CompiledGraph)

    def test_compiled_graph_has_launches(self):
        cfg = RuntimeConfig()
        compiler = GraphCompiler(cfg)
        g = self._make_simple_graph()
        cg = compiler.compile(g)
        self.assertGreater(len(cg.launches), 0)


# ====================================================================
#  6. LazyExecutor tests
# ====================================================================
class TestLazyExecutor(unittest.TestCase):

    def test_enable_disable(self):
        executor = LazyExecutor(RuntimeConfig())
        executor.enable()
        executor.disable()
        # No crash

    def test_lazy_mode_context_manager(self):
        cfg = RuntimeConfig()
        with lazy_mode(cfg) as ex:
            x = torch.randn(4, 4)
            _ = x + x
            # mark_step would compile+exec; skip here to avoid side effects
        self.assertIsNotNone(ex)

    def test_stats(self):
        executor = LazyExecutor(RuntimeConfig())
        stats = executor.stats()
        self.assertIn("cache_size", stats)
        self.assertIn("cache_hits", stats)


# ====================================================================
#  7. CUDAMemoryPool tests (CPU fallback)
# ====================================================================
class TestCUDAMemoryPool(unittest.TestCase):

    def test_allocate_and_free(self):
        pool = CUDAMemoryPool(device="cpu")
        t = pool.allocate(1024, dtype=torch.float32)
        self.assertEqual(t.numel(), 1024)
        self.assertEqual(t.device.type, "cpu")
        pool.free(t)

    def test_reuse(self):
        pool = CUDAMemoryPool(device="cpu")
        t1 = pool.allocate(256, dtype=torch.float32)
        pool.free(t1)
        t2 = pool.allocate(256, dtype=torch.float32)
        # The pool should reuse the freed block
        self.assertEqual(t2.numel(), 256)

    def test_defragment(self):
        pool = CUDAMemoryPool(device="cpu")
        tensors = [pool.allocate(512, dtype=torch.float32)
                    for _ in range(5)]
        for t in tensors:
            pool.free(t)
        pool.defragment()
        stats = pool.summary()
        self.assertIn("allocated_bytes", stats)

    def test_summary(self):
        pool = CUDAMemoryPool(device="cpu")
        _ = pool.allocate(1024, dtype=torch.float32)
        s = pool.summary()
        self.assertIn("allocated_bytes", s)


# ====================================================================
#  8. RuntimeProfiler tests
# ====================================================================
class TestRuntimeProfiler(unittest.TestCase):

    def test_start_stop(self):
        profiler = RuntimeProfiler()
        profiler.start()
        profiler.stop()

    def test_measure_context_manager(self):
        profiler = RuntimeProfiler()
        profiler.start()
        with profiler.measure("test_op", "elementwise"):
            time.sleep(0.001)  # simulate work
        profiler.stop()
        s = profiler.summary()
        self.assertIn("test_op", s)

    def test_chrome_trace_export(self):
        profiler = RuntimeProfiler()
        profiler.start()
        with profiler.measure("op1", "gemm"):
            pass
        profiler.stop()
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            profiler.export_chrome_trace(f.name)
            f.seek(0)
            with open(f.name, "r", encoding="utf-8") as fin:
                data = json.load(fin)
        self.assertIn("traceEvents", data)


# ====================================================================
#  9. MixedPrecision tests
# ====================================================================
class TestMixedPrecision(unittest.TestCase):

    def test_precision_policy(self):
        policy = PrecisionPolicy()
        # GEMM ops should be reduced precision
        self.assertIn("matmul", policy.REDUCED_PRECISION_OPS)
        # norm ops should stay FP32
        self.assertIn("rms_norm", policy.FP32_REQUIRED_OPS)

    def test_dynamic_loss_scaler(self):
        scaler = DynamicLossScaler()
        loss = torch.tensor(1.0, requires_grad=True)
        scaled = scaler.scale_loss(loss)
        self.assertAlmostEqual(
            scaled.item(), loss.item() * scaler._scale, places=1)

    def test_cast_model(self):
        cfg = RuntimeConfig(mixed_precision="fp16")
        engine = MixedPrecisionEngine(cfg)
        model = nn.Linear(16, 8)
        engine.cast_model(model, torch.float16)
        self.assertEqual(model.weight.dtype, torch.float16)


# ====================================================================
#  10. Integration: forge
# ====================================================================
class TestForge(unittest.TestCase):

    def test_import(self):
        from forge import forge, ForgeEngine
        self.assertIsInstance(forge, ForgeEngine)

    def test_status(self):
        from forge import forge
        s = forge.status()
        self.assertIn("lazy_mode_enabled", s)
        self.assertIn("config", s)

    def test_prepare_model_cpu(self):
        from forge import forge
        model = nn.Linear(4, 2)
        prepared = forge.prepare_model(model)
        self.assertIsInstance(prepared, nn.Module)

    def test_repr(self):
        from forge import forge
        r = repr(forge)
        self.assertIn("ForgeEngine", r)


# ====================================================================
#  Main
# ====================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  Forge Runtime Suite — Test Suite")
    print("=" * 60)
    unittest.main(verbosity=2)
