from cubewalkers import parser
from cubewalkers.experiment import Experiment


def test_clean_rules_algebraic_to_cpp_ops():
    rules = """
        # comment
        X* = not Y and Z
        Y* = X or False
        """
    cleaned = parser.clean_rules(rules)
    assert cleaned.startswith("X,")
    assert "Y," in cleaned
    assert "!" in cleaned
    assert "&&" in cleaned
    assert "||" in cleaned
    assert "0" in cleaned
    assert "#" not in cleaned


def test_clean_rules_tilde_true_and_pbn():
    rules = "A* = ~B or True\nB* = 0.0 <<= 0.5"
    cleaned = parser.clean_rules(rules)
    assert "!" in cleaned
    assert "1" in cleaned
    assert "A__reserved_mask[a__reserved]" in cleaned


def test_name_adjustment():
    assert parser.name_adjustment("3A") == "number_3A"
    assert parser.name_adjustment("B+") == "B_plus_"
    assert parser.name_adjustment("(C)") == "_C_"
    assert parser.name_adjustment("A-B/C") == "A_B_C"
    assert parser.name_adjustment("x\\y") == "xy"


def test_adjust_rules_for_experiment_none_is_noop():
    rules = "A,\tB\n"
    assert parser.adjust_rules_for_experiment(rules, None) == rules


def test_adjust_rules_for_experiment_applies_overrides():
    exp = Experiment("A,0,inf,1")
    rules = "A,\tA\nB,\tA\n"
    adjusted = parser.adjust_rules_for_experiment(rules, exp)
    assert "t__reserved" in adjusted
    assert "B," in adjusted


def test_bnet2rawkernel_builds_kernel_with_experiment():
    rules = """
    A* = A
    B* = A and B
    """
    exp = Experiment("A,1,2,1")
    kernel, varnames, body = parser.bnet2rawkernel(
        rules, "test_kernel_cpu", experiment=exp
    )
    assert varnames == ["A", "B"]
    assert "void test_kernel_cpu" in body
    assert "A__reserved_input" in body
    assert "n__reserved==0" in body
    assert "A__reserved_clamp_active" in body
    assert "A__reserved_clamp_value" in body
    assert "if(A__reserved_clamp_active[n__reserved])" in body
    assert kernel is not None


def test_bnet2rawkernel_skip_clean():
    cleaned = parser.clean_rules("A* = !B\nB* = A")
    kernel, varnames, body = parser.bnet2rawkernel(
        cleaned, "skip_clean_kernel", skip_clean=True
    )
    assert varnames == ["A", "B"]
    assert "!" in body or "A__reserved_input" in body
    assert "A__reserved_clamp_active" in body
    assert kernel is not None


def test_regulators2lutkernel_builds_kernel():
    node_regulators = [[], [0, 1], [2, -1]]
    kernel, body = parser.regulators2lutkernel(node_regulators, "lut_kernel_cpu")
    assert "void lut_kernel_cpu" in body
    assert "A__reserved_LUT" in body
    assert "A__reserved_clamp_active" in body
    assert "A__reserved_clamp_value" in body
    assert "if(A__reserved_clamp_active[n__reserved])" in body
    assert "n__reserved==0" in body
    assert "n__reserved==1" in body
    assert kernel is not None
