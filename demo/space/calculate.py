"""Bounded arithmetic, unit conversions and ISO date math for public chat."""
import ast
from datetime import date, timedelta
from decimal import (
    ROUND_HALF_EVEN, Context, Decimal, DivisionByZero, InvalidOperation, Overflow, Underflow,
    localcontext,
)
import operator
import re

DESCRIPTION = (
    "Calculate arithmetic (+ - * / % **, parentheses), convert units (12 mi to km, "
    "20 C to F) for length, mass, US volume, time, speed or temperature. Do ISO date math "
    "(2024-02-28 + 1 day, 2024-03-01 - 2024-02-28)."
)

_NUMBER = r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_CONVERSION = re.compile(rf"([+-]?{_NUMBER}) *([a-z°/]+) +(?:to|in) +([a-z°/]+)", re.ASCII | re.I)
_ISO_DATE = r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
_DATE_START = re.compile(_ISO_DATE)
_DATE_DIFFERENCE = re.compile(rf"({_ISO_DATE}) *- *({_ISO_DATE})")
_DATE_SHIFT = re.compile(rf"({_ISO_DATE}) *([+-]) *([0-9]{{1,7}})(?: *days?)?", re.ASCII | re.I)
_ARITHMETIC = re.compile(r"[0-9eE+*/%.() -]+")
_TRANSLATIONS = str.maketrans({"−": "-", "×": "*", "÷": "/", "^": "**"})
_CONTEXT = Context(
    prec=28, rounding=ROUND_HALF_EVEN, Emin=-99, Emax=99, clamp=0, flags=[],
    traps=[DivisionByZero, InvalidOperation, Overflow, Underflow],
)
_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNIT_GROUPS = (
    {"mm": "0.001", "cm": "0.01", "m": "1", "km": "1000",
     "in": "0.0254", "ft": "0.3048", "yd": "0.9144", "mi": "1609.344"},
    {"mg": "0.000001", "g": "0.001", "kg": "1",
     "oz": "0.028349523125", "lb": "0.45359237"},
    {"ml": "0.001", "l": "1", "tsp": "0.00492892159375", "tbsp": "0.01478676478125",
     "floz": "0.0295735295625", "cup": "0.2365882365", "pt": "0.473176473",
     "qt": "0.946352946", "gal": "3.785411784"},
    {"ms": "0.001", "s": "1", "min": "60", "h": "3600", "day": "86400", "days": "86400"},
    {"m/s": "3.6", "km/h": "1", "mph": "1.609344", "kn": "1.852"},
)
_ALIASES = {
    alias: unit
    for unit, aliases in {
        "mi": "mile miles", "km": "kilometer kilometers kilometre kilometres",
        "m": "meter meters metre metres", "ft": "foot feet", "in": "inch inches",
        "cm": "centimeter centimeters centimetre centimetres", "yd": "yard yards",
        "kg": "kilogram kilograms", "lb": "pound pounds lbs", "oz": "ounce ounces",
        "h": "hour hours hr hrs", "min": "minute minutes", "s": "second seconds",
        "c": "celsius", "f": "fahrenheit", "k": "kelvin",
    }.items()
    for alias in aliases.split()
}
_UNIT_LABELS = {
    "ml": "mL", "l": "L", "tsp": "US tsp", "tbsp": "US tbsp", "floz": "US fl oz",
    "cup": "US cup", "pt": "US pt", "qt": "US qt", "gal": "US gal",
}
_TEMPERATURES = {"c": "°C", "f": "°F", "k": "K"}


def _format(value: Decimal) -> str:
    if not value.is_finite():
        raise ValueError
    if not value:
        return "0"
    value = value.normalize()
    return format(value, "f" if -6 <= value.adjusted() <= 20 else "e")


def _expression(node: ast.expr, source: str, context: Context, depth: int = 0) -> Decimal:
    if depth > 20:
        raise ValueError
    if isinstance(node, ast.Constant):
        # Use the source spelling to avoid the AST's binary float and alternative bases.
        digits = source[node.col_offset:node.end_col_offset]
        if re.fullmatch(_NUMBER, digits):
            return context.create_decimal(digits)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _expression(node.operand, source, context, depth + 1)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left = _expression(node.left, source, context, depth + 1)
        right = _expression(node.right, source, context, depth + 1)
        if isinstance(node.op, ast.Pow) and (abs(right) > 32 or right != right.to_integral_value()):
            raise ValueError
        return _OPERATORS[type(node.op)](left, right)
    raise ValueError


def _convert(raw: str, source: str, target: str, context: Context) -> str:
    value = context.create_decimal(raw)
    source, target = (_ALIASES.get(unit, unit) for unit in (source.lower(), target.lower()))
    from_temp, to_temp = source.removeprefix("°"), target.removeprefix("°")
    if from_temp in _TEMPERATURES and to_temp in _TEMPERATURES:
        if from_temp != to_temp:
            if from_temp == "f":
                value = (value - 32) * 5 / 9
            elif from_temp == "k":
                value -= Decimal("273.15")
            if to_temp == "f":
                value = value * 9 / 5 + 32
            elif to_temp == "k":
                value += Decimal("273.15")
        return f"{_format(value)} {_TEMPERATURES[to_temp]}"
    for group in _UNIT_GROUPS:
        if source in group and target in group:
            if group[source] != group[target]:
                value = value * Decimal(group[source]) / Decimal(group[target])
            return f"{_format(value)} {_UNIT_LABELS.get(target, target)}"
    raise ValueError


def _date_math(query: str) -> str:
    if match := _DATE_DIFFERENCE.fullmatch(query):
        first, second = map(date.fromisoformat, match.groups())
        days = (first - second).days
        return f"{days} {'day' if abs(days) == 1 else 'days'}"
    if match := _DATE_SHIFT.fullmatch(query):
        start, sign, days = match.groups()
        return (date.fromisoformat(start) + timedelta(days=int(sign + days))).isoformat()
    raise ValueError


def evaluate(query: str) -> str:
    """Return a calculation result or raise ValueError without echoing the input."""
    if type(query) is str and len(query) <= 160 and query.isprintable():
        query = query.strip().translate(_TRANSLATIONS)
        try:
            with localcontext(_CONTEXT) as context:
                if match := _CONVERSION.fullmatch(query):
                    return _convert(*match.groups(), context)
                if _DATE_START.match(query):
                    return _date_math(query)
                if _ARITHMETIC.fullmatch(query):
                    return _format(_expression(ast.parse(query, mode="eval").body, query, context))
        except (ArithmeticError, SyntaxError, ValueError):
            pass
    raise ValueError("Invalid calculation.")
