import os
import langextract as lx
import textwrap
from collections import Counter, defaultdict
from langfuse import get_client
# IMPORTANT: importing `langfuse.openai` is what actually instruments the OpenAI
# SDK. It runs `register_tracing()` at import time, monkey-patching
# `openai.resources.chat.completions.Completions.create` for ALL OpenAI clients
# in the process — including the one langextract creates internally. Without this
# import, `get_client()` alone produces NO traces.
import langfuse.openai  # noqa: F401  (side effect: patches the OpenAI SDK)
from langextract.factory import ModelConfig
from dotenv import load_dotenv 
load_dotenv()

# Initialize Langfuse client
langfuse = get_client()
 
# Verify connection
if langfuse.auth_check():
    print("Langfuse client is authenticated and ready!")
else:
    print("Authentication failed. Please check your credentials and host.")


# Text with interleaved medication mentions
input_text = """
The patient was prescribed Lisinopril and Metformin last month.
He takes the Lisinopril 10mg daily for hypertension, but often misses
his Metformin 500mg dose which should be taken twice daily for diabetes.
"""


# Define extraction prompt
prompt_description = """
Extract medications with their details, using attributes to group related information:

1. Extract entities in the order they appear in the text
2. Each entity must have a 'medication_group' attribute linking it to its medication
3. All details about a medication should share the same medication_group value
"""

# Define example data with medication groups
examples = [
    lx.data.ExampleData(
        text="Patient takes Aspirin 100mg daily for heart health and Simvastatin 20mg at bedtime.",
        extractions=[
            # First medication group
            lx.data.Extraction(
                extraction_class="medication",
                extraction_text="Aspirin",
                attributes={"medication_group": "Aspirin"}  # Group identifier
            ),
            lx.data.Extraction(
                extraction_class="dosage",
                extraction_text="100mg",
                attributes={"medication_group": "Aspirin"}
            ),
            lx.data.Extraction(
                extraction_class="frequency",
                extraction_text="daily",
                attributes={"medication_group": "Aspirin"}
            ),
            lx.data.Extraction(
                extraction_class="condition",
                extraction_text="heart health",
                attributes={"medication_group": "Aspirin"}
            ),

            # Second medication group
            lx.data.Extraction(
                extraction_class="medication",
                extraction_text="Simvastatin",
                attributes={"medication_group": "Simvastatin"}
            ),
            lx.data.Extraction(
                extraction_class="dosage",
                extraction_text="20mg",
                attributes={"medication_group": "Simvastatin"}
            ),
            lx.data.Extraction(
                extraction_class="frequency",
                extraction_text="at bedtime",
                attributes={"medication_group": "Simvastatin"}
            )
        ]
    )
]


# Use the Hugging Face router (OpenAI-compatible) endpoint
config = ModelConfig(
    model_id="openai/gpt-oss-120b:novita",  # valid HF router model id
    provider="openai",
    provider_kwargs={
        "base_url": "https://router.huggingface.co/v1",  # LM Studio endpoint
        "api_key": os.environ.get("HF_TOKEN", ""),  # any non-empty string; LM Studio ignores it
        "temperature": 0.1,      # deterministic extraction
        # IMPORTANT: by default the OpenAI provider sends
        #   response_format={"type": "json_object"}  (OpenAI "JSON mode")
        # but LM Studio's server only accepts "json_schema" or "text" and
        # returns: 400 'response_format.type' must be 'json_schema' or 'text'.
        # Override it to plain text and let fence_output (below) carry the JSON.
        # "response_format": {"type": "json_object"},
    },
)
 
# Wrap the extraction in a Langfuse span so the underlying OpenAI call(s) are
# grouped under a single, named trace instead of appearing as orphan generations.
with langfuse.start_as_current_span(name="medical_relationship_extraction") as span:
    span.update(input={"text": input_text})
    result = lx.extract(
        text_or_documents=input_text,
        prompt_description=prompt_description,
        examples=examples, # OpenAI structured outputs emit native JSON via response_format. Using fence_output=True may cause parsing issues.
        config=config,
        fence_output=False,
        # use_schema_constraints=False,
    )
    span.update(output={"num_extractions": len(result.extractions)})

# Short-lived scripts must flush: Langfuse sends traces from a background thread,
# so without an explicit flush the process can exit before data is delivered.
langfuse.flush()

# Display grouped medications
print(f"Input text: {input_text.strip()}\n")
print("Extracted Medications:")

# Group by medication
medication_groups = {}
for extraction in result.extractions:
    if not extraction.attributes or "medication_group" not in extraction.attributes:
        print(f"Warning: Missing medication_group for {extraction.extraction_text}")
        continue

    group_name = extraction.attributes["medication_group"]
    medication_groups.setdefault(group_name, []).append(extraction)

# Print each medication group
for med_name, extractions in medication_groups.items():
    print(f"\n* {med_name}")
    for extraction in extractions:
        position_info = ""
        if extraction.char_interval:
            start, end = extraction.char_interval.start_pos, extraction.char_interval.end_pos
            position_info = f" (pos: {start}-{end})"
        print(f"  • {extraction.extraction_class.capitalize()}: {extraction.extraction_text}{position_info}")

# Save and visualize the results
lx.io.save_annotated_documents(
    [result],
    output_name="medical_relationship_extraction.jsonl",
    output_dir="."
)

# Generate the interactive visualization
html_content = lx.visualize("medical_relationship_extraction.jsonl")
with open("medical_relationship_visualization.html", "w") as f:
    if hasattr(html_content, 'data'):
        f.write(html_content.data)  # For Jupyter/Colab
    else:
        f.write(html_content)

print("Interactive visualization saved to medical_relationship_visualization.html")