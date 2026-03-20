package main

enum Op {
    case ADD
    case MULT
    case NONE
}

case class Tensor(value: Double, parents: List[Tensor] = List.empty, op: Op = Op.NONE) {
    def apply_operation(b: Tensor)(f: (Double, Double) => Double, opType: Op): Tensor = {
        Tensor(f(this.value, b.value), parents=List(this, b), opType)
    }
    
    def sum(b: Tensor): Tensor = {
        this.apply_operation(b)(_ + _, Op.ADD)
    }

    def mul(b: Tensor): Tensor = {
        this.apply_operation(b)(_ * _, Op.MULT)
    }

    def backward: Map[Tensor, Double] = {
        def build_topo(node: Tensor, visited: Set[Tensor], topo: List[Tensor]): (Set[Tensor], List[Tensor]) = {
            if (visited.contains(node)) (visited, topo)
            else {
                val new_visited = visited + node
                val (updated_visited, updated_topo) = node.parents.foldLeft((new_visited, topo)) { case ((v, t), p) => build_topo(p, v, t) }
                (updated_visited, node :: updated_topo)
            }
        }

        val (_, topo) = build_topo(this, Set.empty, List.empty)
        val grads = Map(this -> 1.0)

        topo.foldLeft(grads) { (gradsMap, t) =>
            val curGrad = gradsMap.getOrElse(t, 0.0)

            t.op match {
                case Op.ADD => t.parents.foldLeft(gradsMap)((m, p) => m.updated(p, m.getOrElse(p, 0.0) + curGrad))
                case Op.MULT => t.parents match {
                    case List(par1, par2) =>
                        gradsMap
                            .updated(par1, gradsMap.getOrElse(par1, 0.0) + (par2.value * curGrad))
                            .updated(par2, gradsMap.getOrElse(par2, 0.0) + (par1.value * curGrad))
                    case _ => gradsMap
                }
                case Op.NONE => gradsMap
            }
        }
    }
}

def apply_grads(params: List[Tensor], grads: Map[Tensor, Double], learning_rate: Double): List[Tensor] = {
    params.map { p =>
        val g = grads.getOrElse(p, 0.0)
        Tensor(p.value - learning_rate * g)
    }
}

@main
def main: Unit = {
    val data = List(
        ((0.0, 0.0), 0.0),
        ((0.0, 1.0), 0.0),
        ((1.0, 0.0), 0.0),
        ((1.0, 1.0), 1.0)
    )
    val lr = 0.01
    val epochs = 1000

    // initialize parameters
    var weightA = Tensor(scala.util.Random.between(-1, 1))
    var weightB = Tensor(scala.util.Random.between(-1, 1))
    var bias = Tensor(scala.util.Random.between(-1, 1))

    def forward(x1: Tensor, x2: Tensor, target: Tensor): (Tensor, Tensor) = {
        val yPred = x1.mul(weightA).sum(x2.mul(weightB)).sum(bias)
        val diff = yPred.sum(target.mul(Tensor(-1)))
        val loss = diff.mul(diff) // squared error
        (yPred, loss)
    }

    for (epoch <- 1 to epochs) {
        val losses = data.map { case ((x1, x2), target) =>
            val x1T = Tensor(x1)
            val x2T = Tensor(x2)
            val targetT = Tensor(target)
            val (_, loss) = forward(x1T, x2T, targetT)
            val grads = loss.backward
            val updated = apply_grads(List(weightA, weightB, bias), grads, learning_rate = lr)
            weightA = updated(0)
            weightB = updated(1)
            bias = updated(2)
            loss.value
        }
        val avgLoss = losses.sum / losses.size
        println(s"epoch $epoch loss=$avgLoss wA=${weightA.value} wB=${weightB.value} bias=${bias.value}")
    }

    println("\nAND results table after training:")
    data.foreach { case ((x1, x2), target) =>
     val x1T = Tensor(x1)
        val x2T = Tensor(x2)
        val targetT = Tensor(target)
        val (yPred, _) = forward(x1T, x2T, targetT)
        println(f"($x1%.0f AND $x2%.0f) => pred=${yPred.value}%.4f target=${targetT.value}%.0f")
    }
}