# Test various functions and combinations in nnbolt
import pytest
import torch.nn as nn
import os
import sys


# Add parent directory to sys.path
absolute_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# Add the absolute path to sys.path
sys.path.append(absolute_path)

from nnbolt import parse_component, parse_arg, build, describe, bolt_meta, bolt_from_params

def test_parse_component_valid():
    """Test parse_component with valid input strings."""
    nnstring = "L[o]AreD[p=0.5]"
    components = parse_component(nnstring)
    
    assert len(components) == 3
    assert components[0] == {'type': 'L', 'arg': 'd,o'}
    assert components[1] == {'type': 'A', 'enum': 're'}
    assert components[2] == {'type': 'D', 'arg': 'p=0.5'}


def test_parse_component_invalid_component():
    """Test parse_component with an unrecognized component."""
    nnstring = "X[d,o]"
    with pytest.raises(ValueError, match="Unrecognized component 'X'"):
        parse_component(nnstring)


def test_parse_component_missing_closing_bracket():
    """Test parse_component with a missing closing bracket."""
    nnstring = "L[d,o"
    with pytest.raises(ValueError, match="Opening '\\[' at position .* does not have a matching closing '\\]'"):
        parse_component(nnstring)


def test_parse_arg_valid():
    """Test parse_arg with valid arguments."""
    inf = bolt_meta['L']
    arg_str = "d,o"
    d, o = 64, 10
    
    args, kwargs = parse_arg(arg_str, inf, d, o)
    
    assert args == [64, 10]
    assert kwargs == {}


def test_parse_arg_invalid_positional():
    """Test parse_arg with invalid positional arguments."""
    inf = bolt_meta['L']
    arg_str = "invalid_arg,o"
    d, o = 64, 10
    
    with pytest.raises(ValueError, match="Invalid value 'invalid_arg' at position 0 for 'Linear'"):
        parse_arg(arg_str, inf, d, o)


def test_parse_arg_invalid_named():
    """Test parse_arg with invalid named arguments."""
    inf = bolt_meta['D']
    arg_str = "p=2.0"
    d, o = 64, 10
    
    with pytest.raises(ValueError, match="Invalid named argument 'p=2.0' for 'Dropout'"):
        parse_arg(arg_str, inf, d, o)


def test_build_valid():
    """Test build with valid BOLT string."""
    nnstring = "L[o]AreD[p=0.5]"
    d, o = 64, 10
    
    model = build(nnstring, d, o)
    
    assert isinstance(model, nn.Sequential)
    assert len(model) == 3
    assert isinstance(model[0], nn.Linear)
    assert isinstance(model[1], nn.ReLU)
    assert isinstance(model[2], nn.Dropout)


def test_build_invalid_component():
    """Test build with an invalid component."""
    nnstring = "X[d,o]"
    d, o = 64, 10
    
    with pytest.raises(ValueError, match="Unrecognized component 'X'"):
        build(nnstring, d, o)


def test_build_two_layer():
    """Test build with a two-layer BOLT string."""
    nnstring = "L[d*2]AreL[o]"
    d, o = 64, 10
    
    model = build(nnstring, d, o)
    
    assert isinstance(model, nn.Sequential)
    assert len(model) == 3
    assert isinstance(model[0], nn.Linear)
    assert model[0].in_features == 64
    assert model[0].out_features == 128
    assert isinstance(model[1], nn.ReLU)
    assert isinstance(model[2], nn.Linear)
    assert model[2].in_features == 128
    assert model[2].out_features == 10


def test_build_two_layer_fixed():
    """Test build with a two-layer BOLT string."""
    nnstring = "L[128]AreL[o]"
    d, o = 64, 10
    
    model = build(nnstring, d, o)
    
    assert isinstance(model, nn.Sequential)
    assert len(model) == 3
    assert isinstance(model[0], nn.Linear)
    assert model[0].in_features == 64
    assert model[0].out_features == 128
    assert isinstance(model[1], nn.ReLU)
    assert isinstance(model[2], nn.Linear)
    assert model[2].in_features == 128
    assert model[2].out_features == 10


def test_build_three_layer():
    """Test build with a three-layer BOLT string."""
    nnstring = "L[d*2]AreL[d*0.5]AreL[o]"
    d, o = 64, 10
    
    model = build(nnstring, d, o)
    
    assert isinstance(model, nn.Sequential)
    assert len(model) == 5
    assert isinstance(model[0], nn.Linear)
    assert model[0].in_features == 64
    assert model[0].out_features == 128
    assert isinstance(model[1], nn.ReLU)
    assert isinstance(model[2], nn.Linear)
    assert model[2].in_features == 128
    assert model[2].out_features == 32
    assert isinstance(model[3], nn.ReLU)
    assert isinstance(model[4], nn.Linear)
    assert model[4].in_features == 32
    assert model[4].out_features == 10


def test_describe_valid():
    """Test describe with valid BOLT string."""
    nnstring = "L[o]AreD[p=0.5]"
    d, o = 64, 10
    
    description = describe(nnstring, d, o)
    
    assert isinstance(description, str)
    # The function `describe` needs implementation to return a description
    # Once implemented, add specific checks here


def test_describe_invalid_component():
    """Test describe with an invalid component."""
    nnstring = "X[o]"
    d, o = 64, 10
    
    with pytest.raises(ValueError, match="Unrecognized component 'X'"):
        describe(nnstring, d, o)
