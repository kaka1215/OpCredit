"""Replay three synthetic KG walks on CPU using the same credit functions as training."""

from typing import ClassVar

from opcredit import (
    AnswerNeighborhood,
    DecisionRecorder,
    Direction,
    Rollout,
    branch_outcome_credit,
    trajectory_credit,
)
from opcredit.agent.environment import EnvironmentConfig, NavigationEnvironment
from opcredit.agent.prompts import answer_text, explore_text, relation_text
from opcredit.training.reward import task_reward

QUESTION = "In which city was the director of River Lights born?"
DIRECTOR = "film.film.directed_by"
PRODUCER = "film.film.produced_by"
BIRTHPLACE = "people.person.place_of_birth"
NATIONALITY = "people.person.nationality"
LIMITS = EnvironmentConfig(
    max_hops=2,
    relation_candidates=2,
    entity_candidates=1,
    neighbor_limit=1,
    mediator_predicate_limit=1,
)


class FilmGraph:
    labels: ClassVar[dict[str, str]] = {
        "m.film": "River Lights",
        "m.director": "Mira Chen",
        "m.producer": "Evan Hart",
        "m.kyoto": "Kyoto",
        "m.japan": "Japan",
        "m.dublin": "Dublin",
    }
    triples = (
        ("m.film", DIRECTOR, "m.director"),
        ("m.film", PRODUCER, "m.producer"),
        ("m.director", BIRTHPLACE, "m.kyoto"),
        ("m.director", NATIONALITY, "m.japan"),
        ("m.producer", BIRTHPLACE, "m.dublin"),
    )

    def name(self, entity: str) -> str:
        return self.labels[entity]

    def edges(self, entity: str, direction: Direction):
        for head, relation, tail in self.triples:
            if direction == Direction.INCOMING:
                head, tail = tail, head
            if head == entity:
                yield relation, tail

    def predicates(self, entity: str, direction: Direction) -> tuple[str, ...]:
        return tuple(relation for relation, _ in self.edges(entity, direction))

    def neighbors(
        self, entity: str, predicate: str, direction: Direction, limit: int
    ) -> tuple[str, ...]:
        matches = (node for rel, node in self.edges(entity, direction) if rel == predicate)
        return tuple(matches)[:limit]


class KeepOrder:
    def order(self, question: str, texts: list[str]) -> list[int]:
        return list(range(len(texts)))


def replay(graph: FilmGraph, rollout_id: str, relations: tuple[str, ...]) -> Rollout:
    env = NavigationEnvironment(graph, KeepOrder(), QUESTION, "m.film", LIMITS)
    recorder = DecisionRecorder()

    def step(text: str) -> None:
        state = env.state
        operation, frontier, _ = env.execute(text)
        # One placeholder token per decision suffices for operation-level credit.
        recorder.record(state, operation, 1, frontier)

    for relation in relations:
        (name,) = env.entities.values()
        step(explore_text(name, "outgoing"))
        step(relation_text(name, relation))
    step(answer_text(list(env.entities.values())))
    reward = task_reward(env.predicted_names, (graph.name("m.kyoto"),))
    return recorder.finish("cwq:demo", rollout_id, reward)


def main() -> None:
    graph = FilmGraph()
    rollouts = [
        replay(graph, "1", (DIRECTOR, BIRTHPLACE)),
        replay(graph, "2", (DIRECTOR, NATIONALITY)),
        replay(graph, "3", (PRODUCER, BIRTHPLACE)),
    ]
    grpo = trajectory_credit(rollouts, epsilon=1e-6)
    boc = branch_outcome_credit(rollouts, epsilon=1e-6)
    neighborhood = AnswerNeighborhood.from_graph(
        graph, ["m.kyoto"], max_predicates=2, max_neighbors=2
    )

    print(QUESTION)
    print("Rollout  First relation  Answer    Reward      Q      V     GRPO      BOC    FTC")
    for rollout, baseline, estimates in zip(rollouts, grpo, boc, strict=True):
        first_relation = rollout.decisions[1]
        relation = first_relation.operation.arguments[0].split(".")[-1]
        answer = graph.name(rollout.decisions[-1].operation.arguments[0])
        estimate = estimates[1]
        print(
            f"{rollout.rollout_id:>7}  {relation:<14}  {answer:<8}  {rollout.terminal_reward:>6.0f}"
            f"  {estimate.operation_return:5.3f}  {estimate.context_return:5.3f}"
            f"  {baseline:+7.3f}  {estimate.credit:+7.3f}  {neighborhood.credit(first_relation):+5.0f}"
        )


if __name__ == "__main__":
    main()
