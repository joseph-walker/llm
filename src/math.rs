use rand::distr::uniform::SampleUniform;
use rand::distr::{Distribution as _, Uniform};
use rand::rngs::ThreadRng;

pub fn softmax(xs: &[f64]) -> Vec<f64> {
    let xsi = xs.iter().copied();

    let max = xsi.clone().fold(f64::NEG_INFINITY, f64::max);
    let exp = xsi.map(|x| f64::exp(x - max));

    let sum: f64 = exp.clone().sum();

    exp.map(|e| e / sum).collect()
}

pub fn uniform_n<T>(n: usize, low: T, high: T, rng: &mut ThreadRng) -> Vec<T>
where
    T: SampleUniform,
{
    Uniform::new(low, high)
        .unwrap()
        .sample_iter(rng)
        .take(n)
        .collect()
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn softmax_works() {
        let epsilon = 0.01;

        let softmaxed = softmax(&[2.0, 1.0, 0.1]);

        assert!((softmaxed[0] - 0.66).abs() < epsilon);
        assert!((softmaxed[1] - 0.24).abs() < epsilon);
        assert!((softmaxed[2] - 0.10).abs() < epsilon);
    }
}
