#[derive(Debug)]
enum NodeOrigin {
    Add(usize, usize),
    Mul(usize, usize),
    Exp(usize),
    Ln(usize),
    Leaf,
}

#[derive(Debug)]
struct Node {
    value: f64,
    gradient: f64,
    origin: NodeOrigin,
}

impl Node {
    fn new(value: f64, origin: NodeOrigin) -> Self {
        Node {
            value,
            gradient: 0.0,
            origin,
        }
    }

    fn value(&self) -> f64 {
        self.value
    }

    fn gradient(&self) -> f64 {
        self.gradient
    }
}

#[derive(Debug)]
pub struct Tape {
    nodes: Vec<Node>,
}

impl Tape {
    pub fn new() -> Self {
        Tape { nodes: Vec::new() }
    }

    pub fn leaf(&mut self, value: f64) -> usize {
        self.push(Node::new(value, NodeOrigin::Leaf))
    }

    pub fn mul(&mut self, a: usize, b: usize) -> usize {
        self.push(Node::new(
            self.value(a) * self.value(b),
            NodeOrigin::Mul(a, b),
        ))
    }

    pub fn add(&mut self, a: usize, b: usize) -> usize {
        self.push(Node::new(
            self.value(a) + self.value(b),
            NodeOrigin::Add(a, b),
        ))
    }

    pub fn ln(&mut self, a: usize) -> usize {
        self.push(Node::new(
            self.value(a).ln(),
            NodeOrigin::Ln(a),
        ))
    }

    pub fn exp(&mut self, a: usize) -> usize {
        self.push(Node::new(
            self.value(a).exp(),
            NodeOrigin::Exp(a),
        ))
    }

    pub fn backward(&mut self, from: usize) -> () {
        for i in (0..=from).rev() {
            let node = &mut self.nodes[i];

            // The gradient of the first node in back propagation is always 1
            if from == i {
                node.gradient = 1.0;
            }

            let g = node.gradient;

            match node.origin {
                NodeOrigin::Add(a, b) => {
                    self.nodes[a].gradient += g;
                    self.nodes[b].gradient += g;
                }
                NodeOrigin::Mul(a, b) => {
                    self.nodes[a].gradient += self.nodes[b].value * g;
                    self.nodes[b].gradient += self.nodes[a].value * g;
                }
                NodeOrigin::Exp(a) => {
                    self.nodes[a].gradient += node.value * g;
                }
                NodeOrigin::Ln(a) => {
                    self.nodes[a].gradient += g / self.nodes[a].value;
                }
                NodeOrigin::Leaf => (),
            }
        }
    }

    fn push(&mut self, node: Node) -> usize {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    fn value(&self, a: usize) -> f64 {
        self.nodes[a].value()
    }

    fn gradient(&self, a: usize) -> f64 {
        self.nodes[a].gradient()
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn it_back_propagates_1() {
        let mut tape = Tape::new();

        // f = a * b + a
        let a = tape.leaf(2.0);
        let b = tape.leaf(3.0);
        let ab = tape.mul(a, b);
        let f = tape.add(ab, a);

        tape.backward(f);

        assert_eq!(tape.gradient(a), 4.0);
        assert_eq!(tape.gradient(b), 2.0);
    }

    #[test]
    fn it_back_propagates_2() {
        let mut tape = Tape::new();

        // f = a * a
        let a = tape.leaf(3.0);
        let f = tape.mul(a, a);

        tape.backward(f);

        assert_eq!(tape.value(f), 9.0);
        assert_eq!(tape.gradient(a), 6.0);
    }

    #[test]
    fn it_back_propagates_3() {
        let mut tape = Tape::new();

        // f = a * a * a
        let a = tape.leaf(2.0);
        let b = tape.mul(a, a);
        let f = tape.mul(a, b);

        tape.backward(f);

        assert_eq!(tape.value(f), 8.0);
        assert_eq!(tape.gradient(a), 12.0);
    }

    #[test]
    fn it_back_propagates_4() {
        let mut tape = Tape::new();

        // f = (a + b) * c
        let a = tape.leaf(2.0);
        let b = tape.leaf(3.0);
        let c = tape.leaf(4.0);

        let ab = tape.add(a, b);
        let f = tape.mul(ab, c);

        tape.backward(f);

        assert_eq!(tape.value(f), 20.0);
        assert_eq!(tape.gradient(a), 4.0);
        assert_eq!(tape.gradient(b), 4.0);
        assert_eq!(tape.gradient(c), 5.0);
    }

    #[test]
    fn it_back_propagates_5() {
        let mut tape = Tape::new();

        // f = ln(a * b)
        let a = tape.leaf(2.0);
        let b = tape.leaf(5.0);

        let ab = tape.mul(a, b);
        let f = tape.ln(ab);

        tape.backward(f);

        assert_eq!((tape.value(f) - 2.302585).abs() < 0.01, true);
        assert_eq!(tape.gradient(a), 0.5);
        assert_eq!(tape.gradient(b), 0.2);
    }

    #[test]
    fn it_back_propagates_6() {
        let mut tape = Tape::new();

        // f = ln(exp(a))
        let a = tape.leaf(1.7);
        let l = tape.exp(a);
        let f = tape.ln(l);

        tape.backward(f);

        assert_eq!((tape.value(f) - 1.7).abs() < 0.01, true);
        assert_eq!(tape.gradient(a), 1.0);
    }

    #[test]
    fn it_back_propagates_7() {
        let mut tape = Tape::new();

        // f = ln(exp(a) + exp(b)) [softmax]
        let a = tape.leaf(1.0);
        let b = tape.leaf(2.0);
        let aa = tape.exp(a);
        let bb = tape.exp(b);
        let c = tape.add(aa, bb);
        let f = tape.ln(c);

        tape.backward(f);

        assert_eq!((tape.value(f) - 2.31326).abs() < 0.01, true);
        assert_eq!((tape.gradient(a) - 0.26894).abs() < 0.01, true);
        assert_eq!((tape.gradient(b) - 0.73105).abs() < 0.01, true);
    }
}
