"""Typed signatures for the classes of the extension.

PyO3 gives a class the names and defaults of its constructor's arguments but
not their types, so Jupyter's ``?`` and shift-tab would show none. They are in
the type stub the wheel ships, and :func:`add_types` copies them from it.
"""

import ast
import inspect
from pathlib import Path

from yamc import _core


class _Annotation(str):
    """An annotation as written: a plain ``str`` would show in quotes."""

    __slots__ = ()

    def __repr__(self):
        return str(self)


class _BareNames(ast.NodeTransformer):
    """``builtins.str`` and ``typing.Optional`` as the docs write them, leaving
    the strings inside a ``Literal[...]`` alone."""

    def visit_Attribute(self, node):
        self.generic_visit(node)
        if isinstance(node.value, ast.Name) and node.value.id in {"builtins", "typing", "yamc"}:
            return ast.copy_location(ast.Name(id=node.attr, ctx=ast.Load()), node)
        return node


def _annotations(constructor):
    args = constructor.args
    named = (*args.posonlyargs, *args.args, args.vararg, *args.kwonlyargs, args.kwarg)
    return {
        a.arg: _Annotation(ast.unparse(_BareNames().visit(a.annotation)))
        for a in named
        if a is not None and a.annotation is not None
    }


def add_types():
    """Give each class with a constructor a typed ``__signature__``."""
    stub = ast.parse((Path(__file__).parent / "_core" / "__init__.pyi").read_text(encoding="utf-8"))
    for node in stub.body:
        cls = getattr(_core, node.name, None) if isinstance(node, ast.ClassDef) else None
        # No text signature: the class has no constructor to describe.
        if getattr(cls, "__text_signature__", None) is None:
            continue
        annotations = {}
        for member in node.body:
            if isinstance(member, ast.FunctionDef) and member.name in ("__new__", "__init__"):
                annotations = _annotations(member)
        signature = inspect.signature(cls)
        cls.__signature__ = signature.replace(
            parameters=[
                p.replace(annotation=annotations.get(p.name, p.annotation))
                for p in signature.parameters.values()
            ]
        )
