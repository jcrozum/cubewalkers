from cubewalkers import conversions


def test_cpp2bnet_rewrites_operators():
    cpp_rules = "A* = B && !C || D\n# keep comment || &&\nE* = True"
    bnet = conversions.cpp2bnet(cpp_rules)
    assert "B & !C | D" in bnet
    assert "# keep comment || &&" in bnet
    assert "E* = True" in bnet
