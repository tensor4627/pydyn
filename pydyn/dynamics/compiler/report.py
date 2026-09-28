"""Human-readable preparation reports without probing the running trajectory."""


def format_execution_plan(report):
    """Format Simulation.prepare() output; submissions are not kernel counts."""
    lines = [f"Backend: {report.get('backend', 'unknown')} ({report.get('execution_type', 'unknown')})"]
    for node in report.get('operator_compilation', ()):
        indices = ','.join(map(str, node.get('operator_indices', ())))
        names = ', '.join(node.get('operators', ()))
        lines.append(f"[{indices}] {names}: {node.get('kind', 'unknown')}")
        for key in ('reason', 'reads', 'writes', 'provider_route', 'instruction_range', 'graph_submissions'):
            if node.get(key) is not None:
                lines.append(f"  {key}: {node[key]}")
        for boundary in node.get('python_boundaries', ()):
            lines.append(f"  Python @{boundary['instruction_position']}: {boundary['reason']} "
                         f"({boundary['target']}, {boundary['properties']})")
    for reason in report.get('fallbacks', ()):
        lines.append(f"Boundary/fallback: {reason}")
    lines.append('Graph submissions are static per-step counts, not CUDA kernel counts or timings.')
    return '\n'.join(lines)
