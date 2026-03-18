package main

case class Tensor(value: Double, parents: List[Tensor] = List.empty) {
    def op(b: Tensor)(f: (Double, Double) => Double): Tensor = {
        Tensor(f(this.value, b.value), parents=List(this, b))
    }
    
    def sum(b: Tensor): Tensor = {
        this.op(b)(_ + _)
    }

    def mul(b: Tensor): Tensor = {
        this.op(b)(_ * _)
    }
}

@main
def main: Unit = {
    val a: Tensor = Tensor(10)
    val b: Tensor = Tensor(15)
    val c: Tensor = Tensor(2)

    val d = a.sum(b).mul(c)
    println(d)
}