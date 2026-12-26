"""Read-only static inventory of Python dependencies and repeated function bodies."""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

EXCLUDED = {'tests', '__pycache__', '.ipynb_checkpoints', '.pytest_cache'}
CORE = {'models', 'configuration', 'preprocessing'}


def module_name(path, package):
    parts = path.relative_to(package).with_suffix('').parts
    if parts[-1] == '__init__':
        parts = parts[:-1]
    return '.'.join((package.name, *parts))


def modules(package):
    return {module_name(path, package): path for path in sorted(package.rglob('*.py')) if not EXCLUDED.intersection(path.relative_to(package).parts) and not path.name.startswith('test_') and not path.name.endswith('_test.py')}


def imports(tree, module, path, names):
    scope = module if path.name == '__init__.py' else module.rpartition('.')[0]
    direct = set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            direct.add(id(node))
    for node in ast.walk(tree):
        candidates = []
        if isinstance(node, ast.Import):
            candidates = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            prefix = node.module or ''
            if node.level:
                try:
                    prefix = importlib.util.resolve_name('.' * node.level + prefix, scope)
                except ImportError:
                    continue
            for alias in node.names:
                child = f'{prefix}.{alias.name}'
                candidates.append(child if child in names else prefix)
        for target in candidates:
            if target in names and target != module:
                yield target, id(node) in direct


def find_cycles(graph):
    index = 0
    indices, low, stack, on_stack, components = {}, {}, [], set(), []

    def visit(node):
        nonlocal index
        indices[node] = low[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)
        for target in sorted(graph[node]):
            if target not in indices:
                visit(target)
                low[node] = min(low[node], low[target])
            elif target in on_stack:
                low[node] = min(low[node], indices[target])
        if low[node] == indices[node]:
            component = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                component.append(member)
                if member == node:
                    break
            if len(component) > 1:
                components.append(sorted(component))

    for node in sorted(graph):
        if node not in indices:
            visit(node)
    return sorted(components)


def audit(package):
    package = Path(package).resolve(strict=True)
    paths = modules(package)
    graph = {module: set() for module in paths}
    all_edges, cross, repeated = set(), Counter(), defaultdict(list)
    boundary = set()
    for module, path in paths.items():
        tree = ast.parse(path.read_bytes(), filename=str(path))
        for target, direct in imports(tree, module, path, paths):
            all_edges.add((module, target))
            if direct:
                graph[module].add(target)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = node.body[1:] if ast.get_docstring(node) is not None else node.body
                signature = (type(node).__name__, ast.dump(node.args), tuple(ast.dump(item) for item in body), tuple(ast.dump(item) for item in node.decorator_list), ast.dump(node.returns) if node.returns else None)
                if sum(1 for item in body for _ in ast.walk(item)) >= 20:
                    repeated[signature].append(f'{module}:{node.name}:{node.lineno}')
    for source, target in all_edges:
        a, b = source.split('.')[1:2], target.split('.')[1:2]
        if a and b and a != b:
            cross[(a[0], b[0])] += 1
            if a[0] in CORE and b[0] == 'experiments':
                boundary.add((source, target))
    return {'modules': len(paths), 'resolved_internal_import_edges': len(all_edges), 'direct_import_cycles': find_cycles(graph), 'cross_package_edges': [{'source': a, 'target': b, 'count': n} for (a,b),n in sorted(cross.items())], 'core_to_experiment_edges': sorted(boundary), 'identical_function_ast_candidates': sorted(sorted(items) for items in repeated.values() if len(items) > 1), 'limitations': ['Static AST review only; dynamic imports, implicit package initialisation, external app imports and runtime dependencies may be missed.', 'Direct cycles include unconditional top-level import statements only. Imports in conditionals or functions appear in overall edges, not direct cycles.', 'Identical syntax does not imply interchangeable scientific semantics; candidates require review.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = json.dumps(audit(args.package), indent=2) + '\n'
    if args.output is None:
        print(report, end='')
    else:
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(report)


if __name__ == '__main__':
    main()
