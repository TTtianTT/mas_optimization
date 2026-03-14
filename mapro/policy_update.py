"""
MAPRO Stage 3: Preference-based Policy Update.
Updates prompt pools and reward models using multi-level feedback.
"""
import logging
import random
from typing import Optional

from core.llm import LLMClient
from core.agents import AgentPrompt
from core.benchmarks import BenchmarkSample
from core.topology import MASDAG

logger = logging.getLogger(__name__)


PROMPT_MUTATION_TEMPLATE = """You are an expert prompt engineer refining a system prompt for an AI agent in a multi-agent pipeline.

=== Current Prompt ===
{current_prompt}

=== Feedback ===
{feedback}

=== Mutation Strategy ===
{mutation_strategy}

Based on the feedback and mutation strategy, generate an improved version of the prompt.
- Keep the core purpose and role unchanged
- Address the issues identified in the feedback
- Make only targeted modifications (trust region constraint)

Output ONLY the improved prompt, nothing else:"""


BLAME_GENERATION_TEMPLATE = """You are analyzing a failure in a multi-agent pipeline. An upstream agent produced output that caused issues for a downstream agent.

=== Upstream Agent ===
Name: {upstream_name}
Prompt: {upstream_prompt}
Output: {upstream_output}

=== Downstream Agent ===
Name: {downstream_name}
Failed because: {global_feedback}

Generate a specific blame message identifying what the upstream agent should have done differently to help the downstream agent succeed.

Output ONLY the blame message:"""


CRITIC_TEMPLATE = """You are a critic evaluating whether a system prompt is good (accepted) or bad (rejected) for an AI agent.

=== Agent Role ===
{agent_role}

=== Prompt to Evaluate ===
{prompt}

=== Expected Good Behavior ===
{expected_output}

=== Actual Performance Score ===
{score}/1.0

Should this prompt be classified as 'accepted' (good) or 'rejected' (bad)?
Output ONLY 'accepted' or 'rejected':"""


MUTATION_STRATEGIES = [
    "Add more specific constraints and format requirements.",
    "Simplify the instructions while keeping key points.",
    "Add error handling guidance.",
    "Emphasize step-by-step reasoning.",
    "Add examples of expected output format.",
]


class PolicyUpdater:
    """
    MAPRO Stage 3: Preference-based policy update.

    Uses multi-level feedback to update prompt pools:
    1. Global feedback (execution result)
    2. Local feedback (blame propagation)
    3. Mutation strategy (small edits for trust region)
    """

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def update(
        self,
        dag: MASDAG,
        prompt_pools: dict[int, list[AgentPrompt]],
        assignment: dict[int, int],
        selected_prompts: dict[int, AgentPrompt],
        train_batch: list[BenchmarkSample],
        agent_scores: dict[int, dict[int, float]],
        positive_demos: dict,
        negative_demos: dict,
        benchmark_type: str = "math",
    ) -> tuple[dict, dict, dict]:
        """
        Perform preference-based policy update.

        Returns updated (prompt_pools, positive_demos, negative_demos).
        """
        logger.info("Starting preference-based policy update...")

        # 1. Execute MAS with selected prompts and collect feedback
        global_feedback, agent_outputs = self._collect_execution_feedback(
            dag, selected_prompts, train_batch
        )

        # 2. Generate blame signals (local feedback)
        blame_signals = self._generate_blame_signals(
            dag, selected_prompts, agent_outputs, global_feedback
        )

        # 3. Update preference demonstrations
        positive_demos, negative_demos = self._update_preferences(
            dag, selected_prompts, agent_scores.copy(),
            positive_demos, negative_demos
        )

        # 4. Mutate prompts with multi-level feedback
        prompt_pools = self._mutate_prompt_pools(
            dag, prompt_pools, selected_prompts,
            global_feedback, blame_signals
        )

        return prompt_pools, positive_demos, negative_demos

    def _collect_execution_feedback(
        self,
        dag: MASDAG,
        selected_prompts: dict[int, AgentPrompt],
        train_batch: list[BenchmarkSample],
    ) -> tuple[str, dict]:
        """
        Execute the MAS with selected prompts on training batch.
        Returns global feedback and per-agent outputs.
        """
        successes = 0
        failures = 0
        agent_outputs = {aid: [] for aid in dag.nodes}

        for sample in train_batch[:5]:  # Use small subset for feedback
            outputs = {}
            for agent_id in dag.topological_sort():
                node = dag.nodes[agent_id]
                prompt = selected_prompts.get(agent_id, node.agent.prompt)

                # Build input
                parent_outputs = []
                for pid in dag.get_parents(agent_id):
                    if pid in outputs:
                        parent_outputs.append(outputs[pid])

                input_text = sample.question
                if parent_outputs:
                    input_text += "\n\nPrevious outputs:\n" + "\n".join(parent_outputs)

                old_prompt = node.agent.prompt
                node.agent.prompt = prompt
                try:
                    output = node.agent.run(input_text)
                    outputs[agent_id] = output
                    agent_outputs[agent_id].append(output)
                except Exception as e:
                    outputs[agent_id] = f"ERROR: {e}"
                    agent_outputs[agent_id].append("")
                finally:
                    node.agent.prompt = old_prompt

            # Simple success check
            last_id = dag.topological_sort()[-1]
            if outputs.get(last_id, "").strip():
                successes += 1
            else:
                failures += 1

        total = successes + failures
        success_rate = successes / total if total > 0 else 0

        global_feedback = (
            f"Execution results: {successes}/{total} tasks succeeded "
            f"(success rate: {success_rate:.2%}). "
        )
        if success_rate < 0.5:
            global_feedback += "Major issues detected - agents are producing many failures."
        elif success_rate < 0.8:
            global_feedback += "Some failures detected. Prompts need refinement for edge cases."
        else:
            global_feedback += "Generally good performance. Focus on optimizing remaining failures."

        logger.info(f"  Execution feedback: {global_feedback}")
        return global_feedback, agent_outputs

    def _generate_blame_signals(
        self,
        dag: MASDAG,
        selected_prompts: dict[int, AgentPrompt],
        agent_outputs: dict[int, list[str]],
        global_feedback: str,
    ) -> dict[int, str]:
        """
        Generate blame signals for each agent via reversed topology.
        Each downstream agent blames upstream agents for issues.
        """
        blame_signals = {}

        # Reverse topological order (downstream first)
        reversed_topo = list(reversed(dag.topological_sort()))

        for agent_id in reversed_topo:
            parents = dag.get_parents(agent_id)
            if not parents:
                continue

            for parent_id in parents:
                node = dag.nodes[agent_id]
                parent_node = dag.nodes[parent_id]

                parent_output = ""
                if agent_outputs.get(parent_id):
                    parent_output = agent_outputs[parent_id][0][:300]

                prompt = BLAME_GENERATION_TEMPLATE.format(
                    upstream_name=parent_node.agent.name,
                    upstream_prompt=selected_prompts.get(
                        parent_id, parent_node.agent.prompt
                    ).render()[:200],
                    upstream_output=parent_output,
                    downstream_name=node.agent.name,
                    global_feedback=global_feedback,
                )

                blame = self.llm.generate(prompt, temperature=0.3)
                blame_signals[parent_id] = blame_signals.get(parent_id, "") + f"\n{blame}"

        return blame_signals

    def _update_preferences(
        self,
        dag: MASDAG,
        selected_prompts: dict[int, AgentPrompt],
        agent_scores: dict,
        positive_demos: dict,
        negative_demos: dict,
    ) -> tuple[dict, dict]:
        """
        Update accepted/rejected preference demonstrations using critic LLM.
        """
        for agent_id, node in dag.nodes.items():
            prompt = selected_prompts.get(agent_id, node.agent.prompt)
            scores = agent_scores.get(agent_id, {})

            # Use the score associated with the selected prompt
            best_score = max(scores.values()) if scores else 0.5

            critic_prompt = CRITIC_TEMPLATE.format(
                agent_role=node.agent.role,
                prompt=prompt.render()[:300],
                expected_output="High quality, task-appropriate response",
                score=f"{best_score:.2f}",
            )

            try:
                verdict = self.llm.generate(critic_prompt, temperature=0.1)
                if "accepted" in verdict.lower():
                    pos = positive_demos.get(agent_id, [])
                    pos.append(prompt.instruction)
                    positive_demos[agent_id] = pos[-5:]  # Keep recent
                else:
                    neg = negative_demos.get(agent_id, [])
                    neg.append(prompt.instruction)
                    negative_demos[agent_id] = neg[-5:]
            except Exception as e:
                logger.debug(f"Critic error for agent {agent_id}: {e}")

        return positive_demos, negative_demos

    def _mutate_prompt_pools(
        self,
        dag: MASDAG,
        prompt_pools: dict[int, list[AgentPrompt]],
        selected_prompts: dict[int, AgentPrompt],
        global_feedback: str,
        blame_signals: dict[int, str],
    ) -> dict[int, list[AgentPrompt]]:
        """
        Generate new prompt variations using multi-level feedback.
        Replaces worst candidates in each pool with new mutations.
        """
        for agent_id, pool in prompt_pools.items():
            selected = selected_prompts.get(agent_id)
            if not selected:
                continue

            # Combine feedback sources
            blame = blame_signals.get(agent_id, "No specific blame assigned.")
            strategy = random.choice(MUTATION_STRATEGIES)

            feedback = (
                f"Global feedback: {global_feedback}\n"
                f"Agent-specific blame: {blame}"
            )

            prompt = PROMPT_MUTATION_TEMPLATE.format(
                current_prompt=selected.render()[:500],
                feedback=feedback,
                mutation_strategy=strategy,
            )

            try:
                new_prompt_text = self.llm.generate(prompt, temperature=0.7)
                new_prompt = AgentPrompt(instruction=new_prompt_text.strip())

                # Replace the worst candidate in the pool (keep pool size fixed)
                if len(pool) >= 2:
                    pool[-1] = new_prompt  # Replace last (could be more sophisticated)
                else:
                    pool.append(new_prompt)

            except Exception as e:
                logger.debug(f"Mutation error for agent {agent_id}: {e}")

        return prompt_pools
