"""Use zero-stride waveform buffers for the low-order multistart fits."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import torch

from rerun.k2_initial_jump_20261202 import check_graph_lm_iteration as full


class BroadcastGraph(full.IterationGraph):
    def __init__(self, operation, tensors, setup):
        first, *others = tensors
        shared = torch.empty_like(first[:1]).expand_as(first)
        self.inputs = (shared, *(torch.empty_like(t) for t in others))
        self.load(tensors)
        current = torch.cuda.current_stream()
        setup.wait_stream(current)
        with torch.cuda.stream(setup):
            operation(*self.inputs)
        current.wait_stream(setup)
        self.load(tensors)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.status = operation(*self.inputs)

    def load(self, tensors):
        self.inputs[0][:1].copy_(tensors[0][:1])
        for buffer, tensor in zip(self.inputs[1:], tensors[1:]):
            buffer.copy_(tensor)


class SharedWaveSolver(full.IterationSolver):
    def __init__(self, device):
        super().__init__(device)
        self.shared_graphs = {}
        self.shared_steps = 0

    def fit(self, x, initial, iterations=30):
        if not (1<len(x)<=12 and x.stride()==(0,1) and x.dtype==torch.complex128
                and initial.dtype==torch.float64 and initial.is_contiguous()
                and iterations>0 and torch.cuda.current_stream()==self.stream):
            return super().fit(x, initial, iterations)
        key = (len(x),initial.shape[1])
        graph = self.shared_graphs.get(key)
        if graph is None and not self.capture:
            self.eager_steps += 1
            return self.eager(x, initial, iterations)
        state = self._linear_state(x, initial)
        damping = initial.new_full((len(initial),), 1e-3)
        inputs = (x, initial, damping, *state)
        if (any(t.is_conj() or t.is_neg() or not t.is_contiguous() for t in inputs[1:])
                or x.is_conj() or x.is_neg()):
            self.eager_steps += 1
            return self.eager(x, initial, iterations)
        if graph is None:
            torch.cuda.synchronize()
            start = perf_counter_ns()
            graph = BroadcastGraph(self.iterate, inputs, self.setup)
            torch.cuda.synchronize()
            self.capture_ms.append((perf_counter_ns()-start)*1e-6)
            self.shared_graphs[key] = graph
        graph.load(inputs)
        for step in range(iterations):
            graph.graph.replay()
            stop, failed_solve, failed_rank = graph.status.tolist()
            self.graph_steps += 1
            self.shared_steps += 1
            if failed_solve or failed_rank:
                self.failed += int(failed_solve)
                self.rank_fallbacks += int(failed_rank)
                return self.eager(x, initial, iterations)
            if stop:
                break
        _, points, _, _, _, amplitude, residual = graph.inputs
        counts = torch.full((len(x),),step+1,device=x.device,dtype=torch.int64)
        return points.clone(), amplitude.clone(), residual.clone(), counts


@torch.inference_mode()
def smoke():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(20261204)
    device = torch.device("cuda")
    eager = full.partial.control.ConstantLMSolver(device)
    graph = SharedWaveSolver(device)
    for k,n in ((2,8),(3,4)):
        for _ in range(4):
            x = torch.randn(1,128,device=device,dtype=torch.complex128).expand(n,-1)
            p = torch.rand(n,k,2,device=device,dtype=torch.float64)*40-20
            for a,b in zip(eager.fit(x,p,12),graph.fit(x,p,12)):
                assert torch.equal(a,b), (n,k,(a-b).abs().max().item())
    assert graph.shared_steps>0
    print("SMOKE_OK",graph.shared_steps,list(graph.shared_graphs),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    smoke()
    one_step = full.IterationSolver
    solvers = []

    def make_solver(device):
        solver = SharedWaveSolver(device)
        solvers.append(solver)
        return solver

    arguments = [str(Path(full.__file__)), "--out", str(args.out)]
    with patch.object(full.partial,"GraphSolver",one_step), patch.object(full,"IterationSolver",make_solver):
        with patch.object(sys,"argv",arguments):
            full.main()
    solver, = solvers
    assert len(solver.shared_graphs) == 2 and solver.shared_steps > 0
    replay = full.partial.control.replay
    report = replay.load(args.out)
    report.update(shared_shapes=list(solver.shared_graphs), shared_steps=solver.shared_steps,
                  broadcast_source_sha256=replay.digest(Path(__file__)))
    args.out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
