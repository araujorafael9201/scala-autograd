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
                case Op.ADD => t.parents.foldLeft(gradsMap)((gradsMap, p) => {gradsMap + (p -> curGrad)})
                case Op.MULT => {
                    t.parents match {
                        case List(par1, par2) => gradsMap
                                                    .updated(par1, gradsMap.getOrElse(par1, 0.0) + (par2.value * curGrad))
                                                    .updated(par2, gradsMap.getOrElse(par2, 0.0) + (par1.value * curGrad))
                        case Nil => gradsMap
                    }
                }
                case Op.NONE => gradsMap
            }
        }
    }
}

@main
def main: Unit = {
    val a: Tensor = Tensor(10)
    val b: Tensor = Tensor(15)
    val c: Tensor = Tensor(2)

    val d = a.sum(b).mul(c)
    val grads = d.backward
    println(grads.map({case (t, g) => (t.value, g)}))
}