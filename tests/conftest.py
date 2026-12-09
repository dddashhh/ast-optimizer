import os

import pytest
try:
    from hypothesis import settings
except ImportError:
    settings = None

from ast_optimizer.input_layer.ast_builder import ASTBuilder

if settings is not None:
    settings.register_profile("synthesis", max_examples=100, deadline=None)
    settings.register_profile(
        "ci",
        parent=settings.get_profile("synthesis"),
        derandomize=True,
        database=None,
    )
    settings.load_profile(os.getenv("HYPOTHESIS_PROFILE", "synthesis"))



@pytest.fixture
def builder():
    return ASTBuilder()
