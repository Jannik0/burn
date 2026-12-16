use super::*;
use burn_tensor::TensorData;
use burn_tensor::Tolerance;

#[test]
fn should_diff_sqrt() {
    let data_1 = TensorData::from([[0.0, 1.0], [3.0, 4.0]]);
    let data_2 = TensorData::from([[6.0, 7.0], [9.0, 10.0]]);

    let device = AutodiffDevice::new();
    let tensor_1 = TestTensor::<2>::from_data(data_1, &device).require_grad();
    let tensor_2 = TestTensor::from_data(data_2, &device).require_grad();

    let tensor_3 = tensor_1.clone().matmul(tensor_2.clone().sqrt());
    let tensor_4 = tensor_3.matmul(tensor_2.clone());
    let grads = tensor_4.backward();

    let grad_1 = tensor_1.grad(&grads).unwrap();
    let grad_2 = tensor_2.grad(&grads).unwrap();

    let tolerance = Tolerance::default().set_half_precision_relative(1e-3);
    let expected = TensorData::from([[82.112640, 99.083275], [82.112640, 99.083275]]);
    grad_1
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance);

    let expected = TensorData::from([[30.309311, 33.120457], [34.581974, 38.769463]]);
    grad_2
        .to_data()
        .assert_approx_eq::<FloatElem>(&expected, tolerance);
}

#[test]
fn should_diff_sqrt_at_signed_zero() {
    // sqrt'(x) = 1 / (2 sqrt(x)), and sqrt(-0) = -0, so the gradient is +inf at +0 and -inf
    // at -0 (as in PyTorch).
    let device = AutodiffDevice::new();
    let tensor = TestTensor::<1>::from_data([0.0, -0.0, 4.0], &device).require_grad();

    let grads = tensor.clone().sqrt().sum().backward();
    let grad = tensor
        .grad(&grads)
        .unwrap()
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap();

    assert_eq!(grad, [f32::INFINITY, f32::NEG_INFINITY, 0.25]);
}
