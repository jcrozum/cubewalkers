from cubewalkers import parser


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


def test_name_adjustment():
    assert parser.name_adjustment("3A") == "number_3A"
    assert parser.name_adjustment("B+") == "B_plus_"
    assert parser.name_adjustment("(C)") == "_C_"
    assert parser.name_adjustment("A-B/C") == "A_B_C"
