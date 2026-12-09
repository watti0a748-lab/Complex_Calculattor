import ast
import cmath
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class Calculator:
    history: List[str] = field(default_factory=list)

    @staticmethod
    def parse_complex(text: str) -> complex:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Empty input.")

        normalized = cleaned.replace("I", "j").replace("i", "j")
        if normalized.lower() in ("j", "+j"):
            return 1j
        if normalized.lower() == "-j":
            return -1j

        try:
            return complex(normalized)
        except ValueError as exc:
            raise ValueError(f"Invalid complex number: {text!r}") from exc

    def add(self, a: complex, b: complex) -> complex:
        result = a + b
        self._log(f"({a}) + ({b}) = {result}")
        return result

    def subtract(self, a: complex, b: complex) -> complex:
        result = a - b
        self._log(f"({a}) - ({b}) = {result}")
        return result

    def multiply(self, a: complex, b: complex) -> complex:
        result = a * b
        self._log(f"({a}) * ({b}) = {result}")
        return result

    def divide(self, a: complex, b: complex) -> complex:
        if b == 0:
            raise ZeroDivisionError("Cannot divide by zero.")
        result = a / b
        self._log(f"({a}) / ({b}) = {result}")
        return result

    def magnitude(self, a: complex) -> float:
        result = abs(a)
        self._log(f"|{a}| = {result}")
        return result

    def phase(self, a: complex) -> float:
        result = cmath.phase(a)
        self._log(f"arg({a}) = {result} rad")
        return result

    def conjugate(self, a: complex) -> complex:
        result = a.conjugate()
        self._log(f"conj({a}) = {result}")
        return result

    def to_polar(self, a: complex) -> Tuple[float, float]:
        result = cmath.polar(a)
        self._log(f"polar({a}) = (r={result[0]}, theta={result[1]}) rad")
        return result

    def from_polar(self, r: float, theta: float) -> complex:
        result = cmath.rect(r, theta)
        self._log(f"rect(r={r}, theta={theta}) = {result}")
        return result

    def power(self, a: complex, n: int) -> complex:
        if isinstance(n, bool) or not isinstance(n, int):
            raise ValueError("Exponent must be an integer.")

        result = a ** n
        self._log(f"({a}) ** {n} = {result}")
        return result

    def sqrt(self, a: complex) -> complex:
        result = cmath.sqrt(a)
        self._log(f"sqrt({a}) = {result}")
        return result

    def _log(self, entry: str) -> None:
        self.history.append(entry)

    def show_history(self) -> List[str]:
        return list(self.history)

    def clear_history(self) -> None:
        self.history.clear()


def _as_complex(value: object) -> complex:
    if isinstance(value, bool) or not isinstance(value, (int, float, complex)):
        raise ValueError("Expected a numeric or complex value.")
    return complex(value)


def _as_real(value: object, argument_name: str) -> float:
    number = _as_complex(value)
    if number.imag != 0:
        raise ValueError(f"{argument_name} must be real.")
    return number.real


def _as_integer_exponent(value: object) -> int:
    number = _as_complex(value)
    if number.imag != 0 or not number.real.is_integer():
        raise ValueError("Exponent must be an integer.")
    return int(number.real)


def _require_arity(name: str, args: list, count: int) -> None:
    if len(args) != count:
        raise ValueError(f"{name} expects {count} argument(s).")


def _evaluate_node(calc: Calculator, node: ast.AST):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(
            node.value, (int, float, complex)
        ):
            raise ValueError("Only numeric constants are supported.")
        return complex(node.value)

    if isinstance(node, ast.Name):
        if node.id.lower() in ("i", "j"):
            return 1j
        raise ValueError(f"Unknown name: {node.id!r}")

    if isinstance(node, ast.UnaryOp):
        value = _as_complex(_evaluate_node(calc, node.operand))
        if isinstance(node.op, ast.UAdd):
            return value
        if isinstance(node.op, ast.USub):
            return -value
        raise ValueError("Unsupported unary operator.")

    if isinstance(node, ast.BinOp):
        left = _as_complex(_evaluate_node(calc, node.left))
        right = _as_complex(_evaluate_node(calc, node.right))

        if isinstance(node.op, ast.Add):
            return calc.add(left, right)
        if isinstance(node.op, ast.Sub):
            return calc.subtract(left, right)
        if isinstance(node.op, ast.Mult):
            return calc.multiply(left, right)
        if isinstance(node.op, ast.Div):
            return calc.divide(left, right)
        if isinstance(node.op, ast.Pow):
            return calc.power(left, _as_integer_exponent(right))
        raise ValueError("Unsupported operator.")

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only calculator functions can be called.")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported.")

        name = node.func.id.lower()
        args = [_evaluate_node(calc, arg) for arg in node.args]

        if name in ("abs", "arg", "conj", "polar", "sqrt"):
            _require_arity(name, args, 1)
            value = _as_complex(args[0])
            if name == "abs":
                return calc.magnitude(value)
            if name == "arg":
                return calc.phase(value)
            if name == "conj":
                return calc.conjugate(value)
            if name == "polar":
                return calc.to_polar(value)
            return calc.sqrt(value)

        if name == "rect":
            _require_arity(name, args, 2)
            radius = _as_real(args[0], "Radius")
            theta = _as_real(args[1], "Angle")
            return calc.from_polar(radius, theta)

        if name == "pow":
            _require_arity(name, args, 2)
            value = _as_complex(args[0])
            exponent = _as_integer_exponent(args[1])
            return calc.power(value, exponent)

        raise ValueError(f"Unknown function: {node.func.id!r}")

    raise ValueError("Unsupported expression.")


def evaluate_expression(calc: Calculator, expr: str) -> Optional[str]:
    original = expr
    expr = expr.strip()
    if not expr:
        return None

    normalized = expr.replace("I", "j").replace("i", "j")
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Could not parse expression: {original!r}") from exc

    result = _evaluate_node(calc, tree.body)
    if isinstance(result, tuple):
        radius, theta = result
        return f"(r={radius}, theta={theta})"
    return str(result)


def main() -> None:
    calc = Calculator()
    print("Complex Number Calculator - type 'help' for commands.\n")

    while True:
        try:
            raw = input("calc> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not raw:
            continue

        cmd = raw.lower()

        if cmd in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if cmd == "help":
            print(
                "Enter expressions using +, -, *, /, **, parentheses, and i or j.\n"
                "Functions: abs(x), arg(x), conj(x), polar(x), "
                "rect(r, theta), pow(x, n), sqrt(x).\n"
                "Commands: history, clear, help, quit"
            )
            continue
        if cmd == "history":
            history = calc.show_history()
            if not history:
                print("(history is empty)")
            else:
                for index, entry in enumerate(history, 1):
                    print(f"{index:3d}. {entry}")
            continue
        if cmd == "clear":
            calc.clear_history()
            print("History cleared.")
            continue

        try:
            result = evaluate_expression(calc, raw)
            if result is not None:
                print(f"= {result}")
        except (ZeroDivisionError, ValueError) as exc:
            print(f"Error: {exc}")


if __name__ == "__main__":
    main()