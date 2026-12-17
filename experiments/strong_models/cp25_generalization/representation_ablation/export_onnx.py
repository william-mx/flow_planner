"""Explicit ONNX export of the frozen small network and unrolled Euler steps."""
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as H, numpy_helper as N, TensorProto as T
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent


def export(steps, samples=1):
    weights = dict(np.load(ROOT/'weights.npz'))
    dim = weights['basis'].shape[0]
    architecture = json.loads((ROOT/'architecture.json').read_text())
    nodes, initializers = [], []

    def constant(name, value):
        initializers.append(N.from_array(np.asarray(value), name))
        return name

    def op(kind, inputs, name, **attributes):
        nodes.append(H.make_node(kind, inputs, [name], name=name, **attributes))
        return name

    for layer in architecture['encoder']+architecture['head']:
        name = layer['name']
        w = weights[name+'_w']
        if layer['type'] == 'Conv2D':
            w = w.transpose(3, 2, 0, 1)
        constant(name+'_w', w)
        constant(name+'_b', weights[name+'_b'])
    for name in ['feature_mean', 'feature_scale', 'basis', 'path_mean', 'path_scale']:
        constant(name, weights[name])

    x = op('Transpose', ['image'], 'nchw', perm=[0, 3, 1, 2])
    for layer in architecture['encoder']:
        name, config = layer['name'], layer['config']
        if layer['type'] == 'Conv2D':
            x = op('Conv', [x, name+'_w', name+'_b'], name, auto_pad='SAME_UPPER', strides=config['strides'])
        else:
            if name == 'encoder_5':
                x = op('Transpose', [x], 'nhwc', perm=[0, 2, 3, 1])
                x = op('Flatten', [x], 'flatten', axis=1)
            x = op('Gemm', [x, name+'_w', name+'_b'], name)
        x = op('Relu' if config['activation']=='relu' else 'Elu', [x], name+'_activation')
    x = op('Sub', [x, 'feature_mean'], 'center_features')
    features = op('Div', [x, 'feature_scale'], 'features')
    if samples != 1:
        feature_shape = constant('feature_shape', np.array([samples, 64], np.int64))
        features = op('Expand', [features, feature_shape], 'sample_features')
    state = 'noise'
    constant('dt', np.float32(1/steps))
    for i in range(steps):
        t = constant(f'time_{i}', np.full((samples, 1), i/steps, np.float32))
        x = op('Concat', [features, state, t], f'condition_{i}', axis=1)
        for layer in architecture['head']:
            name = layer['name']
            x = op('Gemm', [x, name+'_w', name+'_b'], f'{name}_step_{i}')
            if layer['config']['activation'] == 'elu':
                x = op('Elu', [x], f'{name}_activation_{i}')
        velocity = op('Mul', [x, 'dt'], f'delta_{i}')
        state = op('Add', [state, velocity], f'state_{i}')
    x = op('Mul', [state, 'path_scale'], 'scaled_coefficients')
    x = op('MatMul', [x, 'basis'], 'decoded')
    x = op('Add', [x, 'path_mean'], 'coordinates')
    shape = constant('path_shape', np.array([samples, 30, 2], np.int64))
    op('Reshape', [x, shape], 'path')
    graph = H.make_graph(nodes, 'PilotNet conditional trajectory flow',
                        [H.make_tensor_value_info('image', T.FLOAT, [1, 66, 200, 1]), H.make_tensor_value_info('noise', T.FLOAT, [samples, dim])],
                        [H.make_tensor_value_info('path', T.FLOAT, [samples, 30, 2])], initializers)
    model = H.make_model(graph, opset_imports=[H.make_opsetid('', 17)], ir_version=9)
    onnx.checker.check_model(model)
    target = ROOT/(f'flow_{steps}.onnx' if samples==1 else f'flow_{steps}_K{samples}.onnx')
    onnx.save(model, target)
    return target


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    ROOT = parser.parse_args().folder
    reference = np.load(ROOT/'reference.npz')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    path = export(20)
    session = ort.InferenceSession(str(path),options,providers=['CPUExecutionProvider'])
    predictions = np.concatenate([session.run(None,dict(image=reference['images'][i:i+1],noise=reference['noise'][i:i+1]))[0] for i in range(64)])
    error = np.linalg.norm(predictions-reference['paths_20'],axis=-1)
    result = dict(mean_waypoint_difference_m=float(error.mean()),max_waypoint_difference_m=float(error.max()))
    assert error.max()<.0001, result
    (ROOT/'onnx_parity.json').write_text(json.dumps(result,indent=2))
    print(ROOT.name,result)
