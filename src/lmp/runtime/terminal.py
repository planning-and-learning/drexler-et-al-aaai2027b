"""A leaf node that returns a fixed action with no successors.

Used as the terminal of a plain ``Flow`` sub-flow: the sub-flow ends cleanly and
propagates that action to the parent (no 'unrouted action' warning), so the parent
GuardedFlow routes the sub-flow as a node on that action.
"""

from __future__ import annotations

from pocketflow import Node


class TerminalNode(Node):
    def __init__(self, action: str):
        super().__init__()
        self.action = action

    def prep(self, shared: object) -> None:
        return None

    def exec(self, prep_res: None) -> None:
        return None

    def post(self, shared: object, prep_res: None, exec_res: None) -> str:
        return self.action
