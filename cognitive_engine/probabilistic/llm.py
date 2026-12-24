"""
LLM integration components for the probabilistic system.
"""

from typing import Dict, List, Any, Optional, Union, Callable
import json
import os


class LLMConfig:
    """
    Configuration for LLM integration.
    """
    
    def __init__(
        self,
        model: str = "gpt-4",
        temperature: float = 0.7,
        max_tokens: int = 1000,
        api_key: Optional[str] = None,
        additional_params: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize LLM configuration.
        
        Args:
            model: Name of the LLM model to use
            temperature: Temperature for generation
            max_tokens: Maximum tokens to generate
            api_key: API key for the LLM service
            additional_params: Additional parameters for the LLM
        """
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.additional_params = additional_params or {}
        
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert the configuration to a dictionary.
        
        Returns:
            Dictionary representation of the configuration
        """
        return {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            **self.additional_params
        }


class LLMConfigurationError(RuntimeError):
    """
    Raised when an LLM interface has no usable client configured.
    """


class LLMInterface:
    """
    Interface for interacting with Language Models in the probabilistic system.

    An ``LLMInterface`` does not fabricate completions. It requires a client
    callable, supplied through constructor injection, that accepts the rendered
    prompt string and returns either a string or a response dictionary.
    Without a client, ``process`` and ``reason`` raise ``LLMConfigurationError``
    before any output can be returned or persisted.
    """
    
    def __init__(
        self,
        model: str = "gpt-4",
        config: Optional[LLMConfig] = None,
        client: Optional[Callable[[str], Any]] = None
    ):
        """
        Initialize the LLM interface.
        
        Args:
            model: Name of the model to use
            config: Configuration for the LLM
            client: Callable that accepts a prompt and returns a response
                string or dictionary. Offline and test doubles are injected
                here; production callers supply a configured API client.
        """
        self.config = config or LLMConfig(model=model)
        self._init_client(client)
        
    def _init_client(self, client: Optional[Callable[[str], Any]] = None):
        """
        Initialize the LLM client.

        This interface does not bundle a provider client. Callers must inject a
        client callable; see the class docstring.
        """
        self.client = client
        
    def _require_client(self) -> Callable[[str], Any]:
        if self.client is None:
            raise LLMConfigurationError(
                "LLMInterface has no client configured. Pass a client callable "
                "to LLMInterface(client=...), or inject a neural_system into "
                "HybridCognitiveEngine. Offline tests must supply an explicit "
                "test double."
            )
        return self.client

    def _call_client(self, prompt: str) -> Any:
        client = self._require_client()
        return client(prompt)
        
    def process(
        self, 
        input_data: str,
        symbolic_context: Optional[Dict[str, Any]] = None,
        memories: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Process input through the LLM.
        
        Args:
            input_data: Input data to process
            symbolic_context: Symbolic context to provide to the LLM
            memories: Relevant memories to include
            
        Returns:
            LLM processing results, either the client's response dictionary or
            ``{"input": input_data, "completion": <client string>}``.
        """
        prompt = self._create_prompt(input_data, symbolic_context, memories)
        response = self._call_client(prompt)
        
        if isinstance(response, dict):
            return {"input": input_data, **response}
        return {
            "input": input_data,
            "completion": str(response)
        }
    
    def reason(
        self,
        query: str,
        symbolic_reasoning: Optional[Dict[str, Any]] = None,
        memories: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Perform reasoning with the LLM.
        
        Args:
            query: The query to reason about
            symbolic_reasoning: Results of symbolic reasoning if available
            memories: Relevant memories to include
            
        Returns:
            LLM reasoning results, either the client's response dictionary or
            ``{"query": query, "conclusion": <client string>}``.
        """
        prompt = self._create_reasoning_prompt(query, symbolic_reasoning, memories)
        response = self._call_client(prompt)
        
        if isinstance(response, dict):
            return {"query": query, **response}
        return {
            "query": query,
            "conclusion": str(response)
        }
    
    def _create_prompt(
        self,
        input_data: str,
        symbolic_context: Optional[Dict[str, Any]] = None,
        memories: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        """
        Create a prompt for the LLM.
        
        Args:
            input_data: Input data to process
            symbolic_context: Symbolic context to provide to the LLM
            memories: Relevant memories to include
            
        Returns:
            Formatted prompt string
        """
        prompt_parts = [f"Input: {input_data}\n"]
        
        if symbolic_context:
            # Include relevant parts of the symbolic context
            prompt_parts.append("Symbolic Context:")
            prompt_parts.append(json.dumps(symbolic_context, indent=2))
            prompt_parts.append("")
        
        if memories and len(memories) > 0:
            # Include relevant memories
            prompt_parts.append("Relevant Memories:")
            for i, memory in enumerate(memories[:3]):  # Limit to 3 memories to keep prompt size reasonable
                prompt_parts.append(f"Memory {i+1}: {memory.get('key', 'Unknown')} - {memory.get('value', '')}")
            prompt_parts.append("")
        
        prompt_parts.append("Please process this information and provide insights.")
        
        return "\n".join(prompt_parts)
    
    def _create_reasoning_prompt(
        self,
        query: str,
        symbolic_reasoning: Optional[Dict[str, Any]] = None,
        memories: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        """
        Create a prompt specifically for reasoning tasks.
        
        Args:
            query: The query to reason about
            symbolic_reasoning: Results of symbolic reasoning if available
            memories: Relevant memories to include
            
        Returns:
            Formatted reasoning prompt
        """
        prompt_parts = [f"Reasoning Query: {query}\n"]
        
        if symbolic_reasoning:
            # Include the results of symbolic reasoning
            prompt_parts.append("Symbolic Reasoning:")
            
            # Include symbolic reasoning steps
            steps = symbolic_reasoning.get('steps', [])
            for step in steps:
                prompt_parts.append(f"  Step {step.get('step')}: {step.get('operation')} - {step.get('result')}")
            
            # Include symbolic conclusion
            conclusion = symbolic_reasoning.get('conclusion', '')
            if conclusion:
                prompt_parts.append(f"  Conclusion: {conclusion}")
            
            prompt_parts.append("")
        
        if memories and len(memories) > 0:
            # Include relevant memories
            prompt_parts.append("Relevant Memories:")
            for i, memory in enumerate(memories[:3]):
                prompt_parts.append(f"Memory {i+1}: {memory.get('key', 'Unknown')} - {memory.get('value', '')}")
            prompt_parts.append("")
        
        prompt_parts.append("Please analyze this query using neural/probabilistic reasoning and provide insights.")
        prompt_parts.append("Include both step-by-step reasoning and a final conclusion.")
        
        return "\n".join(prompt_parts) 