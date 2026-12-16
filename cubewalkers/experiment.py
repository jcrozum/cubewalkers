"""This module contains the
:class:`Experiment<cubewalkers.experiment.Experiment>` class for storing and
manipulating experimental conditions."""

from __future__ import annotations

import math
import re
from io import StringIO
from typing import Iterable

from cubewalkers import parser


def _parse_time_bound(raw: str) -> float:
    """Parse a start/end time; ``inf`` → ``math.inf``."""
    s = raw.strip().lower()
    if s == "inf":
        return math.inf
    return float(s)


def _windows_overlap(a0: float, a1: float, b0: float, b1: float) -> bool:
    """Inclusive interval overlap (same convention as runtime clamps)."""
    return a0 <= b1 and b0 <= a1


def _reject_overlapping_window(
    windows: list[tuple[float, float]],
    t0: float,
    t1: float,
    *,
    label: str,
) -> None:
    for u0, u1 in windows:
        if _windows_overlap(t0, t1, u0, u1):
            raise ValueError(
                f"overlapping experimental controls for {label}: "
                f"[{t0}, {t1}] overlaps [{u0}, {u1}]"
            )
    windows.append((t0, t1))


class Experiment:
    """
    Stores information from user-specified experimental inputs.
    """

    def __init__(self, override_string: str, comment_char: str = "#") -> None:
        """
        Parameters
        ----------
        override_string : str
            Experimental conditions to incorporate. Each line should be in one of the following forms:

            - NodeName,StartTime,EndTime,RuleToSubstitute
            - ParentName-->NodeName,StartTime,EndTime,RuleToSubstitute

            If NodeName ends in a '*', then update is not forced (i.e., the update
            rule becomes fixed to RuleToSubstitute). Otherwise, update is forced,
            and the node NodeName takes the value RuleToSubstitute at each time
            step. Note that this does not make any difference in synchronous update.
            The control can be made permanent by specifying an EndTime of inf.
            If NodeName is preceded by 'ParentName-->', then RuleToSubstitute replaces
            all occurences of ParentName in the update rule for NodeName, and the
            update is never forced. Overlapping time windows on the same node control
            (or the same parent→node edgetic control) raise ``ValueError``.
        comment_char : str, optional
            Empty lines and lines beginning with this character are ignored, by default '#'.
        """
        override_list = sorted(StringIO(override_string))
        self.overrides: dict[str, str] = {}
        self.edge_subs: dict[str, list[tuple[str | None, str]]] = {}
        self.force_update_time_strings: dict[str, str] = {}

        # Track inclusive [ti, tf] windows to reject ill-defined overlaps.
        node_windows: dict[str, list[tuple[float, float]]] = {}
        edge_windows: dict[tuple[str, str], list[tuple[float, float]]] = {}

        for s in override_list:
            s = s.lstrip()
            if len(s.strip()) == 0 or s[0] == comment_char:
                continue
            self._add_control_line(s, node_windows, edge_windows)

    def _add_control_line(
        self,
        line: str,
        node_windows: dict[str, list[tuple[float, float]]],
        edge_windows: dict[tuple[str, str], list[tuple[float, float]]],
    ) -> None:
        varname, ti, tf, rule_override = [x.strip() for x in line.split(",")]
        rule_override = parser.clean_rules(rule_override).strip()
        t0 = _parse_time_bound(ti)
        t1 = _parse_time_bound(tf)
        if t1 < t0:
            raise ValueError(
                f"experimental control for {varname!r}: "
                f"EndTime={t1} < StartTime={t0}"
            )

        if tf == "inf":  # no infinite builtin in cpp/cuda, so we use this hack
            tf = "t__reserved"  # perpetually controlling for "just one more timestep"

        edgetic = "-->" in varname
        parent: str | None = None
        if edgetic:
            parent, varname = [x.strip().lstrip() for x in varname.split("-->")]

        force_update = not edgetic  # no forced update in edgetic control
        if varname[-1] == "*":
            varname = varname[:-1]
            force_update = False

        if edgetic:
            assert parent is not None
            self._add_edgetic_control(
                parent, varname, ti, tf, t0, t1, rule_override, edge_windows
            )
        else:
            self._add_node_control(
                varname, ti, tf, t0, t1, rule_override, force_update, node_windows
            )

    def _add_edgetic_control(
        self,
        parent: str,
        varname: str,
        ti: str,
        tf: str,
        t0: float,
        t1: float,
        rule_override: str,
        edge_windows: dict[tuple[str, str], list[tuple[float, float]]],
    ) -> None:
        key = (parent, varname)
        _reject_overlapping_window(
            edge_windows.setdefault(key, []),
            t0,
            t1,
            label=f"{parent}-->{varname}",
        )
        edge_sub_string = (
            f"( (t__reserved < {ti} || t__reserved > {tf}) && "
            f"({parent})"
            f"|| (t__reserved >= {ti} && t__reserved <= {tf}) && "
            f"({rule_override}) )"
        )
        if varname not in self.edge_subs.keys():
            self.edge_subs[varname] = [(parent, edge_sub_string)]
        else:
            self.edge_subs[varname].append((parent, edge_sub_string))

    def _add_node_control(
        self,
        varname: str,
        ti: str,
        tf: str,
        t0: float,
        t1: float,
        rule_override: str,
        force_update: bool,
        node_windows: dict[str, list[tuple[float, float]]],
    ) -> None:
        _reject_overlapping_window(
            node_windows.setdefault(varname, []),
            t0,
            t1,
            label=varname,
        )
        if varname not in self.overrides.keys():
            self.overrides[varname] = "( original_rule__reserved ) "
            self.force_update_time_strings[varname] = ""
        else:
            self.force_update_time_strings[varname] += " || "

        self.overrides[varname] = (
            f"(t__reserved < {ti} || t__reserved > {tf}) && "
            f"{self.overrides[varname]}"
            f"|| (t__reserved >= {ti} && t__reserved <= {tf}) && "
            f"({rule_override}) "
        )
        if force_update:
            self.force_update_time_strings[
                varname
            ] += f"(t__reserved >= {ti} && t__reserved <= {tf})"
        else:
            self.force_update_time_strings[varname] += "false"

    def new_rule(self, old_rule: str) -> str:
        """
        Modifies an input rule to incorporate the time-dependent experimental conditions
        stored internally.

        Parameters
        ----------
        old_rule : str
            Rule to modify.

        Returns
        -------
        str
            Modified rule, with time dependence.
        """
        varname, old_function = [x.strip() for x in old_rule.split(",")]
        new_function = old_function

        if varname in self.overrides.keys():
            new_function = re.sub(
                "original_rule__reserved", old_function, self.overrides[varname]
            )

        if varname in self.edge_subs.keys():
            for parent, parent_sub in self.edge_subs[varname]:
                new_function = re.sub(rf"\b{parent}\b", parent_sub, new_function)

        return varname + ",\t" + new_function + "\n"

    def time_clamp_string(self, varnames: Iterable[str]) -> str:
        """
        Generates and returns a string that determines when the update mask should
        be ignored because of the experimental conditions.

        Parameters
        ----------
        varnames : Iterable[str]
            Names of the variables in the system.

        Returns
        -------
        str
            String that is interperable as a C++ Boolean expression. When this evaluates
            to true, the update mask is ignored and an update is performed.
        """
        time_clamp_string_parts = [""]
        for i, v in enumerate(varnames):
            if v in self.force_update_time_strings:
                force_string = self.force_update_time_strings[v]
                time_clamp_string_parts.append(
                    f"((n__reserved=={i}) && ({force_string}))"
                )
        return " || ".join(time_clamp_string_parts)
