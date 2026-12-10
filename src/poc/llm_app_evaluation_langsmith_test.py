# Basic LangSmith Integration Example
import os
# Set up environment variables for LangSmith tracing
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "LLM Evaluation Example"
print("Setting up LangSmith tracing...")

"""
from langchain_ollama import ChatOllama
from langsmith import Client
# Create a simple LLM call that will be traced in LangSmith
llm = ChatOllama(model="llama3.2:3b", temperature=0)
response = llm.invoke("Hello, world!")
print(f"Model response: {response.content}")
print("\nThis run has been logged to LangSmith.")
"""

from langsmith import Client
client = Client()
dataset_name = "Financial Advisory RAG Evaluation"
"""
# Create dataset in LangSmith
dataset_name = "Financial Advisory RAG Evaluation"
dataset = client.create_dataset(
    dataset_name=dataset_name,
    description="Evaluation dataset for financial advisory RAG systems covering retirement, investments, and tax planning."
)
# Define structured examples with queries, reference answers, and contexts
financial_examples = [
    {
        "inputs": {
            "question": "What are the tax implications of early 401(k) withdrawal?",
            "context_needed": ["retirement", "taxation", "penalties"]
        },
        "outputs": {
            "answer": "Early withdrawals from a 401(k) typically incur a 10% penalty if you're under 59½ years old, in addition to regular income taxes. However, certain hardship withdrawals may qualify for penalty exemptions.",
            "key_points": ["10% penalty", "income tax", "hardship exemptions"],
            "documents": ["IRS publication 575", "Retirement plan guidelines"]
        }
    },
    {
        "inputs": {
            "question": "How does dollar-cost averaging compare to lump-sum investing?",
            "context_needed": ["investment strategy", "risk management", "market timing"]},
        "outputs": {
            "answer": "Dollar-cost averaging spreads investments over time to reduce timing risk, while lump-sum investing typically outperforms in rising markets due to longer market exposure. DCA may provide psychological benefits through reduced volatility exposure.",
            "key_points": ["timing risk", "market exposure", "psychological benefits"],
            "documents": ["Investment strategy comparisons", "Market timing research"]
        }
    },
    # Additional examples would be added here
]

# Add examples to the dataset
for example in financial_examples:
    client.create_example(
        inputs=example["inputs"],
        outputs=example["outputs"],
        dataset_id=dataset.id
    )
print(f"Created evaluation dataset with {len(financial_examples)} examples")
"""

# Define evaluation configuration
from langchain_classic.smith.evaluation.config import RunEvalConfig

# Define evaluation criteria specific to RAG systems
evaluation_config = RunEvalConfig(
     evaluators=[
        {
            "criteria": {
                "factual_accuracy": "Does the response contain only factually correct information consistent with the reference answer?"
            },
            "evaluator_type": "criteria"
        },
        {
            "criteria": {
                "groundedness": "Is the response fully supported by the retrieved documents without introducing unsupported information?"
            },
            "evaluator_type": "criteria"
        },
        {
            "criteria": {
                "retrieval_relevance": "Are the retrieved documents relevant to answering the question?"
            },
            "evaluator_type": "criteria"
        }
    ]
)

def construct_chain():
    # This would be your actual RAG implementation
    # For example: return RAGChain(...)
    pass

from langchain_classic.smith import run_on_dataset
print("Running on dataset")
results = run_on_dataset(
    client=client,
    dataset_name=dataset_name,
    llm_or_chain_factory=construct_chain,
    evaluation=evaluation_config
)
print("results:", results)