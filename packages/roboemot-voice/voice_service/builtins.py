"""Tools that the service runs itself, for what language models get wrong: dates and arithmetic. See SPEC.md section 11.

Each returns exact facts as JSON, which the helper passes on. None of them runs code it was given: arithmetic is read as a tree
of numbers and operators, and anything else is refused."""

import ast
import json
import math
import operator
import re
from datetime import date, datetime, timedelta

WEEKDAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
MONTHS = "January February March April May June July August September October November December".split()


def _function(name: str, description: str, properties: dict, required: list | None = None) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, **({"required": required} if required else {})}}}


CLOCK = _function("clock", "The weekday, date and time where you are.", {})
DATE_MATH = _function(
    "date_math", "Exact date arithmetic, so you never count days yourself. Give 'from' (default today) and 'to' to get the days "
    "between them, or 'add_days' (negative for earlier) to get that date. With 'from' alone, its weekday. Dates as YYYY-MM-DD, or "
    "MM-DD for the next such day, or today, tomorrow, yesterday.",
    {"from": {"type": "string", "description": "YYYY-MM-DD, MM-DD or today"},
     "to": {"type": "string", "description": "YYYY-MM-DD, MM-DD or today"},
     "add_days": {"type": "integer"}})
CALCULATE = _function(
    "calculate", "Exact arithmetic, so you never calculate in your head. + - * / ^ and brackets, percentages such as '15% of 80' "
    "or '80 + 15%', and sqrt, round, abs, min, max, floor, ceil, log, pi.",
    {"expression": {"type": "string", "description": "such as (12.5 + 7) * 3 or 15% of 80"}}, ["expression"])
CONVERT = _function(
    "convert", "Converts a value between units of length, weight, volume, speed, temperature or time, such as 5 mi to km or "
    "180 C to F.",
    {"value": {"type": "number"}, "from": {"type": "string"}, "to": {"type": "string"}}, ["value", "from", "to"])

GROUPS = {"clock": (CLOCK, DATE_MATH), "calculator": (CALCULATE, CONVERT)}
# How each group shows in the voice's menu: what a person might ask, not how it works.
MENU = {"clock": "clock: today's date and time, how many days until or since a date, the weekday of a date, the date in some days",
        "calculator": "calculator: exact sums, percentages and unit conversions"}


def definitions(groups) -> list[dict]:
    return [tool for group in groups for tool in GROUPS[group]]


def names(groups) -> set[str]:
    return {t["function"]["name"] for t in definitions(groups)}


def run(name: str, arguments, now: datetime | None = None) -> tuple[str, bool]:
    """(content, error) of a built-in tool."""
    now = now or datetime.now()
    arguments = arguments if isinstance(arguments, dict) else {}
    try:
        if name == "clock":
            return json.dumps({"now": f"{WEEKDAYS[now.weekday()]} {now.day} {MONTHS[now.month - 1]} {now.year}, {now:%H:%M}",
                               "date": now.date().isoformat()}), False
        if name == "date_math":
            return json.dumps(date_math(now.date(), arguments.get("from"), arguments.get("to"), arguments.get("add_days"))), False
        if name == "calculate":
            expression = str(arguments.get("expression", ""))
            return json.dumps({"expression": expression, "result": calculate(expression)}), False
        if name == "convert":
            value, result = convert(arguments.get("value"), str(arguments.get("from", "")), str(arguments.get("to", "")))
            return json.dumps({"value": value, "from": arguments.get("from"), "to": arguments.get("to"), "result": result}), False
    except (ValueError, TypeError, ArithmeticError) as exc:
        return f"Could not do that: {exc}", True
    return f"There is no tool called {name}.", True


# --- dates -------------------------------------------------------------------------------------------------------------------

def read_date(text, today: date) -> date:
    text = str(text or "today").strip().lower()
    if text in ("today", "now"):
        return today
    if text in ("tomorrow", "yesterday"):
        return today + timedelta(days=1 if text == "tomorrow" else -1)
    if found := re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", text):
        return date(*map(int, found.groups()))
    if found := re.fullmatch(r"-{0,2}(\d{1,2})-(\d{1,2})", text):  # the next such day, today included
        month, day = map(int, found.groups())
        this_year = date(today.year, month, day) if not (month == 2 and day == 29) else _next_leap_day(today)
        return this_year if this_year >= today else date(today.year + 1, month, day)
    raise ValueError(f"{text!r} is not a date. Use YYYY-MM-DD, MM-DD, today, tomorrow or yesterday")


def _next_leap_day(today: date) -> date:
    year = today.year
    while True:
        try:
            if (found := date(year, 2, 29)) >= today:
                return found
        except ValueError:
            pass
        year += 1


def date_math(today: date, start=None, end=None, add_days=None) -> dict:
    first = read_date(start, today)
    found = {"from": first.isoformat(), "from_weekday": WEEKDAYS[first.weekday()]}
    if end not in (None, ""):
        last = read_date(end, today)
        found.update({"to": last.isoformat(), "to_weekday": WEEKDAYS[last.weekday()], "days": (last - first).days})
    if add_days not in (None, ""):
        days = int(add_days)
        if abs(days) > 100_000:
            raise ValueError("too many days")
        later = first + timedelta(days=days)
        found.update({"add_days": days, "date": later.isoformat(), "weekday": WEEKDAYS[later.weekday()]})
    return found


# --- arithmetic --------------------------------------------------------------------------------------------------------------

OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
             ast.FloorDiv: operator.floordiv, ast.Pow: operator.pow}
FUNCTIONS = {"sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max, "floor": math.floor, "ceil": math.ceil,
             "log": math.log, "log10": math.log10, "exp": math.exp}
CONSTANTS = {"pi": math.pi, "e": math.e}
MAX_EXPRESSION = 300
LIMIT = 1e100


def calculate(expression: str) -> float | int:
    if len(expression) > MAX_EXPRESSION:
        raise ValueError("the expression is too long")
    text = expression.lower().replace("×", "*").replace("÷", "/").replace("^", "**").replace("−", "-")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # 1,000 is a thousand
    # Percentages: "15% of 80" is 15/100*80; "80 + 15%" adds 15% of 80; "80 - 15%" takes it off; any other "15%" is 0.15.
    number = r"\d+(?:\.\d+)?"
    text = re.sub(rf"({number})\s*%\s*of\b", r"(\1/100)*", text)
    text = re.sub(rf"({number}|\))\s*([+-])\s*({number})\s*%", r"\1*(1\g<2>\3/100)", text)
    text = re.sub(rf"({number})\s*%", r"(\1/100)", text)
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        raise ValueError(f"cannot read {expression!r}") from None
    result = _value(tree.body)
    if isinstance(result, float):
        if not math.isfinite(result):
            raise ValueError("the result is not a finite number")
        result = float(f"{result:.12g}")
        if result.is_integer() and abs(result) < 1e15:
            result = int(result)
    return result


def _value(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name) and node.id in CONSTANTS:
        return CONSTANTS[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _value(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        left, right = _value(node.left), _value(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 1000 or abs(left) > 1e6 and abs(right) > 10):
            raise ValueError("that power is too large")
        result = OPERATORS[type(node.op)](left, right)
        if abs(result) > LIMIT:
            raise ValueError("the result is too large")
        return result
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS and not node.keywords
            and len(node.args) <= 10):
        return FUNCTIONS[node.func.id](*(_value(a) for a in node.args))
    raise ValueError("only numbers, + - * / ^, brackets, % and a few functions are allowed")


# --- units -------------------------------------------------------------------------------------------------------------------

UNITS = {  # unit: (kind, how many base units: metre, kilogram, litre, metre per second, second)
    "mm": ("length", 0.001), "cm": ("length", 0.01), "m": ("length", 1.0), "km": ("length", 1000.0), "in": ("length", 0.0254),
    "ft": ("length", 0.3048), "yd": ("length", 0.9144), "mi": ("length", 1609.344), "nmi": ("length", 1852.0),
    "mg": ("weight", 1e-6), "g": ("weight", 0.001), "kg": ("weight", 1.0), "t": ("weight", 1000.0), "oz": ("weight", 0.028349523125),
    "lb": ("weight", 0.45359237), "st": ("weight", 6.35029318),
    "ml": ("volume", 0.001), "cl": ("volume", 0.01), "dl": ("volume", 0.1), "l": ("volume", 1.0), "m3": ("volume", 1000.0),
    "tsp": ("volume", 0.00492892), "tbsp": ("volume", 0.0147868), "floz": ("volume", 0.0295735), "cup": ("volume", 0.24),
    "pt": ("volume", 0.473176), "qt": ("volume", 0.946353), "gal": ("volume", 3.785411784),
    "m/s": ("speed", 1.0), "km/h": ("speed", 1 / 3.6), "mph": ("speed", 0.44704), "kn": ("speed", 0.514444),
    "s": ("time", 1.0), "min": ("time", 60.0), "h": ("time", 3600.0), "day": ("time", 86400.0), "week": ("time", 604800.0),
    "c": ("temperature", None), "f": ("temperature", None), "k": ("temperature", None),
}
ALIASES = {
    "millimetre": "mm", "millimeter": "mm", "centimetre": "cm", "centimeter": "cm", "metre": "m", "meter": "m",
    "kilometre": "km", "kilometer": "km", "inch": "in", "inches": "in", '"': "in", "foot": "ft", "feet": "ft", "'": "ft",
    "yard": "yd", "mile": "mi", "nautical mile": "nmi", "milligram": "mg", "gram": "g", "kilogram": "kg", "kilo": "kg",
    "tonne": "t", "ton": "t", "ounce": "oz", "pound": "lb", "lbs": "lb", "stone": "st", "millilitre": "ml", "milliliter": "ml",
    "centilitre": "cl", "decilitre": "dl", "litre": "l", "liter": "l", "teaspoon": "tsp", "tablespoon": "tbsp",
    "fluid ounce": "floz", "fl oz": "floz", "pint": "pt", "quart": "qt", "gallon": "gal", "kph": "km/h", "kmh": "km/h",
    "km per hour": "km/h", "kilometres per hour": "km/h", "miles per hour": "mph", "knot": "kn", "kt": "kn", "second": "s",
    "sec": "s", "minute": "min", "hour": "h", "hr": "h", "days": "day", "d": "day", "weeks": "week",
    "celsius": "c", "°c": "c", "centigrade": "c", "fahrenheit": "f", "°f": "f", "kelvin": "k",
}


def _unit(text: str) -> str:
    text = " ".join(text.strip().lower().split())
    if text in UNITS:
        return text
    for candidate in (text, text.rstrip("s"), text.removeprefix("degrees ").removeprefix("degree ")):
        if candidate in UNITS:
            return candidate
        if candidate in ALIASES:
            return ALIASES[candidate]
        if candidate.rstrip("s") in ALIASES:
            return ALIASES[candidate.rstrip("s")]
    raise ValueError(f"unknown unit {text!r}")


def convert(value, start: str, end: str) -> tuple[float, float]:
    value = float(value)
    first, last = _unit(start), _unit(end)
    kind, factor = UNITS[first]
    if UNITS[last][0] != kind:
        raise ValueError(f"cannot convert {kind} to {UNITS[last][0]}")
    if kind == "temperature":
        kelvin = {"c": value + 273.15, "f": (value - 32) * 5 / 9 + 273.15, "k": value}[first]
        result = {"c": kelvin - 273.15, "f": (kelvin - 273.15) * 9 / 5 + 32, "k": kelvin}[last]
    else:
        result = value * factor / UNITS[last][1]
    result = float(f"{result:.6g}")
    return value, int(result) if result.is_integer() and abs(result) < 1e15 else result
