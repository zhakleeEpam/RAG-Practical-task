import subprocess
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from huggingface_hub import InferenceClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableConfig
import weaviate
import weaviate.classes as wvc
from weaviate.util import generate_uuid5
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import torch
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from IPython.display import display
import streamlit as st
import time
import keyboard
import os
import psutil

def run_shell_command(command):
    """Universal function to run a shell command, abstracting WSL usage."""
    result = subprocess.run(
        ["wsl", "-e", "bash", "-l", "-c", command],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )
    return {
        "returncode": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
        "success": result.returncode == 0
    }

# --- Wrapper class for the local Embeddings model ---
class LocalHuggingFaceEmbeddings:
    """
    This class adapts a local SentenceTransformer model
    to the LangChain interface, which expects the methods embed_documents and embed_query.
    """
    def __init__(self, model_name):
        print(f"📥 Loading local embedding model: {model_name}...")
        try:
            self.model = SentenceTransformer(model_name)
            print("✅ Local embedding model loaded successfully.")
        except Exception as e:
            print(f"❌ Error loading {model_name}. Falling back to 'all-MiniLM-L6-v2'.")
            print(f"Error details: {e}")
            self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def embed_documents(self, texts):
        # Returns a list of lists
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()

    def embed_query(self, text):
        # Returns a single list
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()


# --- Wrapper class for the local LLM ---
class LocalHuggingFaceChatModel(Runnable):
    """
    A simple wrapper around the Transformers Pipeline to make it compatible
    with LangChain's 'invoke' method and the pipe '|' operator.
    """
    def __init__(self, model_name):
        print(f"📥 Loading local LLM: {model_name}...")
        # This is the 'Automatic Transmission' setup we discussed:
        # 1. device=-1 forces CPU usage.
        # 2. torch_dtype=torch.float32 is the fastest format for CPU.
        self.pipe = pipeline(
            "text-generation",
            model=model_name,
            device=-1,
            torch_dtype=torch.float32
        )
        print("✅ Local LLM loaded successfully.")

    def invoke(self, input_data, config: RunnableConfig = None, **kwargs):
        """
        Adapts LangChain inputs (PromptValue or Messages) to the pipeline format.
        """
        # 1. Convert LangChain input to the list-of-dicts format expected by the pipeline
        messages = []

        # Handle LangChain PromptValue (which has .to_messages())
        if hasattr(input_data, 'to_messages'):
            lc_messages = input_data.to_messages()
            for msg in lc_messages:
                # Map LangChain message types to role strings
                role = "user"
                if msg.type == "system": role = "system"
                elif msg.type == "ai": role = "assistant"

                # Gemma pipeline expects content as a list of dicts or string.
                messages.append({"role": role, "content": [{"type": "text", "text": msg.content}]})

        # Handle raw string input (fallback)
        elif isinstance(input_data, str):
            messages = [{"role": "user", "content": [{"type": "text", "text": input_data}]}]

        # 2. Run the pipeline ("Automatic Transmission")
        # We set max_new_tokens to limit the answer length
        outputs = self.pipe(messages, max_new_tokens=512)

        # 3. Extract the generated text
        # The pipeline returns a list of dicts. The last message is the assistant's reply.
        generated_text = outputs[0]['generated_text'][-1]['content']

        # 4. Return as an AIMessage to satisfy LangChain's StrOutputParser
        return AIMessage(content=generated_text)


class HFServerlessEmbeddings:
    """Обертка над InferenceClient для совместимости с LangChain"""
    def __init__(self, model_name, api_key):
        self.client = InferenceClient(token=api_key)
        self.model_name = model_name

    def embed_documents(self, texts):
        # Используем feature_extraction, который у вас работает
        result = self.client.feature_extraction(texts, model=self.model_name)
        return result.tolist() # Превращаем numpy array в список

    def embed_query(self, text):
        # Для одного запроса
        result = self.client.feature_extraction([text], model=self.model_name)
        return result.tolist()[0]

@st.cache_resource  # 👈 Add the caching decorator
def load_model():
    print("✅ Shell command helpers are defined.")

    # --- DIAL ML MODELS CONFIGURATION ---
    # Create a dummy .env file if it doesn't exist for demonstration purposes
    if not os.path.exists('.env'):
        with open('.env', 'w') as f:
            f.write("HUGGINGFACE_API_TOKEN='YOUR_API'\n")
        print("⚠️ Created a template .env file. Please fill it with your credentials.")


    # Load environment variables from .env file
    load_dotenv()

    # 1. EMBEDDINGS SOURCE
    EMBEDDING_SOURCE = "hf_api" 

    # 2. LLM (CHAT) SOURCE
    LLM_SOURCE = "hf_api"


    # --- CONFIG: HUGGING FACE API (Serverless) ---
    # Requires HUGGINGFACE_API_TOKEN in .env
    # Note: Qwen2.5-72B is currently the best free model on HF. 
    # If "Qwen/Qwen3..." is not available, switch to "Qwen/Qwen2.5-72B-Instruct"
    HF_API_CHAT_MODEL = "Qwen/Qwen2.5-72B-Instruct" 
    HF_API_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2" 
    HF_API_ENDPOINT_BASE = "https://router.huggingface.co"

    # --- VECTOR DATABASE CONFIGURATION: WEAVIATE ---
    WEAVIATE_CONTAINER_NAME = "simple-rag-weaviate"
    WEAVIATE_IMAGE = "semitechnologies/weaviate:1.33.7"
    WEAVIATE_HTTP_PORT = 8080
    WEAVIATE_GRPC_PORT = 50051

    print(f"✅ Configuration loaded.\n   Embeddings: {EMBEDDING_SOURCE}\n   LLM: {LLM_SOURCE}")

    documents_data = [
        # Topic 1: Tech X Synergies
        {
        "title": "Tech X + Brimstone",
        "content": "Tech X + Brimstone creates expanding Brimstone laser rings instead of standard laser circles. The rings grow larger during travel and deal continuous ticking Brimstone damage, resulting in one of the strongest area-damage synergies in the game."
        },
        {
        "title": "Tech X + Homing (Godhead / Sacred Heart)",
        "content": "Tech X + Homing (Godhead or Sacred Heart) makes the laser rings home toward enemies, allowing rings to drift and stick to targets. Godhead also adds a damaging aura, multiplying the synergy’s effectiveness."
        },
        {
        "title": "Tech X + Soy Milk",
        "content": "Tech X + Soy Milk transforms the item into a rapid-fire barrage of tiny laser rings. Although individual rings deal minimal damage, the extremely high fire rate results in devastating DPS, especially at close range."
        },
        {
        "title": "Tech X + Lump of Coal",
        "content": "Tech X + Lump of Coal causes the expanding laser rings to increase in damage as they move farther away from Isaac. Since Tech X rings already travel long distances, the extra scaling multiplies their total impact."
        },
        {
        "title": "Tech X + 20/20 / Inner Eye",
        "content": "Tech X + 20/20 or Inner Eye produces multiple overlapping laser rings per shot. The rings layer on top of one another, rapidly stacking damage on enemies caught within the multi-ring zone."
        },

        # Topic 2: Holy Mantle Synergies
        {
        "title": "Holy Mantle + The Lost",
        "content": "Holy Mantle + The Lost grants The Lost an extra free hit each room (instead of instantly dying), turning an unforgiving character into one of the strongest in the game due to perfect-damage scaling."
        },
        {
        "title": "Holy Mantle + Blanket",
        "content": "Holy Mantle + Blanket gives Isaac a shield at the start of every boss fight in addition to the free hit each room. Together, these items can prevent two hits in every boss encounter."
        },
        {
        "title": "Holy Mantle + Wafer",
        "content": "Holy Mantle + Wafer significantly reduces incoming damage after Holy Mantle’s shield breaks. Even after losing the free hit, harm is reduced to half a heart, maintaining survivability."
        },
        {
        "title": "Holy Mantle + Car Battery (with Holy Card)",
        "content": "Holy Mantle + Car Battery (using Holy Cards) allows Holy Card to apply its shield effect twice, effectively giving two Holy Mantle shields in a room—the equivalent of three free hits total."
        },
        {
        "title": "Holy Mantle + Gnawed Leaf",
        "content": "Holy Mantle + Gnawed Leaf provides complete protection while standing still: Holy Mantle blocks the first hit each room, while Gnawed Leaf makes Isaac invulnerable when stationary—excellent for passive damage builds."
        },

        # Topic 3: Guppy’s Head Synergies
        {
        "title": "Guppy’s Head + Hive Mind",
        "content": "Guppy’s Head + Hive Mind dramatically increases the damage of generated blue flies. Because Guppy’s Head produces flies every room, the amplification is constant and highly impactful."
        },
        {
        "title": "Guppy’s Head + BFFs",
        "content": "Guppy's Head + BFFs boosts the damage of Isaac’s flies, similar to Hive Mind but applying to all familiars and fly-based effects, increasing consistency in multi-source fly builds."
        },
        {
        "title": "Guppy’s Head + Guppy Transformation",
        "content": "Guppy’s Head + Guppy Transformation allows Isaac to spawn blue flies with nearly every tear fired. Combined with the flies generated per room, Isaac quickly becomes a massive fly swarm engine."
        },
        {
        "title": "Guppy’s Head + Battery Items (9-Volt, Car Battery)",
        "content": "Guppy’s Head + Battery Items significantly increases fly production. Car Battery doubles the number of flies produced per room, while 9-Volt reduces charge time to one room."
        },
        {
        "title": "Guppy’s Head + Sharp Plug",
        "content": "Guppy’s Head + Sharp Plug allows Isaac to spend health to recharge the active item on demand, producing flies repeatedly. When paired with defensive items, this becomes a renewable DPS engine."
        },

        # Topic 4: Polyphemus Synergies
        {
        "title": "Polyphemus + Spoon Bender",
        "content": "Polyphemus + Spoon Bender gives Isaac massive, slow, high-damage homing tears. The huge tear size makes the homing effect even more pronounced, ensuring hits on moving enemies."
        },
        {
        "title": "Polyphemus + Brimstone",
        "content": "Polyphemus + Brimstone combines the giant damage multiplier of Polyphemus with Brimstone's piercing laser, producing an extremely powerful sweeping beam."
        },
        {
        "title": "Polyphemus + Technology",
        "content": "Polyphemus + Technology creates a thick, high-damage laser that fires continuously. The Matryoshka damage effect applies through the beam, heavily boosting total DPS."
        },
        {
        "title": "Polyphemus + Quad Shot",
        "content": "Polyphemus + Quad Shot fires four incredibly strong tears simultaneously. Although fire rate drops, each shot deals massive burst damage, often one-shotting minibosses."
        },
        {
        "title": "Polyphemus + 20/20",
        "content": "Polyphemus + 20/20 adds a second equally powerful tear, drastically increasing damage output without reducing Polyphemus’s damage multiplier."
        },

        # Topic 5: Mom’s Knife Synergies
        {
        "title": "Mom’s Knife + Brimstone",
        "content": "Mom’s Knife + Brimstone fuses the knife throw with a Brimstone beam, creating a hybrid attack where the knife deals contact damage while the beam deals continuous laser damage."
        },
        {
        "title": "Mom’s Knife + Tech X",
        "content": "Mom’s Knife + Tech X generates expanding energy rings around the thrown knife. Both the knife and the laser ring deal damage, multiplying overall DPS."
        },
        {
        "title": "Mom’s Knife + Spoon Bender",
        "content": "Mom’s Knife + Spoon Bender gives Isaac a homing knife that curves toward enemies, solving the typical precision requirement and making the build easier to control."
        },
        {
        "title": "Mom’s Knife + Loki’s Horns",
        "content": "Mom’s Knife + Loki’s Horns gives a chance to fire knives in four directions on each attack. The random multi-knife burst can instantly clear entire rooms."
        },
        {
        "title": "Mom’s Knife + Death’s Touch",
        "content": "Mom’s Knife + Death’s Touch boosts the knife’s damage further and adds scythe-style piercing properties, increasing both damage and enemy penetration."
        },

        # Topic 6: Sacred Heart Synergies
        {
        "title": "Sacred Heart + Godhead",
        "content": "Sacred Heart + Godhead combines two of the strongest homing effects in the game, producing massive damage bonuses and a large damaging aura that melts enemies instantly."
        },
        {
        "title": "Sacred Heart + Brimstone",
        "content": "Sacred Heart + Brimstone creates a holy laser beam with increased damage and homing drift, allowing the beam to subtly angle toward targets."
        },
        {
        "title": "Sacred Heart + Tech X",
        "content": "Sacred Heart + Tech X produces slow but extremely high-damage homing laser rings with a large damaging aura, making each ring devastating even without direct hits."
        },
        {
        "title": "Sacred Heart + Monstro’s Lung",
        "content": "Sacred Heart + Monstro’s Lung fires a shotgun spread of massive homing tears, each carrying Sacred Heart’s huge damage multiplier for aggressive close-range power."
        },
        {
        "title": "Sacred Heart + Soy Milk",
        "content": "Sacred Heart + Soy Milk reduces the usual Soy Milk damage penalty significantly thanks to Sacred Heart's x2.3 multiplier, turning Isaac into a rapid-fire homing barrage engine."
        },
        
        # Topic 7: Brimstone Synergies
        {
        "title": "Brimstone + Tammy’s Head",
        "content": "Brimstone + Tammy’s Head fires a powerful burst of mini Brimstone beams in all directions. With enough damage scaling, this synergy can instantly delete bosses."
        },
        {
        "title": "Brimstone + 20/20",
        "content": "Brimstone + 20/20 produces two parallel Brimstone beams, doubling the area coverage and massively increasing room-clearing potential."
        },
        {
        "title": "Brimstone + Proptosis",
        "content": "Brimstone + Proptosis gives Isaac a beam that deals far more damage up close, rewarding aggressive play and delivering devastating burst DPS at point-blank range."
        },
        {
        "title": "Brimstone + Spoon Bender",
        "content": "Brimstone + Spoon Bender gives the laser a homing effect, allowing the beam to curve dynamically toward enemies—a visually striking and powerful synergy."
        },
        {
        "title": "Brimstone + Jacob’s Ladder",
        "content": "Brimstone + Jacob’s Ladder produces electric arcs along the beam, adding chain-lightning effects that electrocute groups of enemies."
        }
    ]

    print(f"✅ Generated {len(documents_data)} documents across 5 topics.")

    # First, ensure no old container with the same name is running
    print(f"--- Stopping and removing any existing container named '{WEAVIATE_CONTAINER_NAME}' ---")
    stop_command = f"docker stop {WEAVIATE_CONTAINER_NAME} 2>/dev/null; docker rm {WEAVIATE_CONTAINER_NAME} 2>/dev/null"
    run_shell_command(stop_command)
    print("Cleanup complete.")

    # Now, run the new Weaviate container
    print(f"\n--- Starting Weaviate container '{WEAVIATE_CONTAINER_NAME}' ---")
    run_command = (
        f"docker run -d "
        f"--name {WEAVIATE_CONTAINER_NAME} "
        f"-p {WEAVIATE_HTTP_PORT}:{WEAVIATE_HTTP_PORT} "
        f"-p {WEAVIATE_GRPC_PORT}:{WEAVIATE_GRPC_PORT} "
        f"-e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true "
        f"-e PERSISTENCE_DATA_PATH=/var/lib/weaviate "
        f"-e DEFAULT_VECTORIZER_MODULE=none "
        f"-e ENABLE_MODULES='' "
        f"-e CLUSTER_HOSTNAME=node1 "
        f"{WEAVIATE_IMAGE}"
    )

    result = run_shell_command(run_command)

    if result["success"]:
        print("✅ Weaviate container started successfully.")
        print("Waiting a few seconds for the service to initialize...")
        import time
        time.sleep(10) # Give Weaviate time to start up
    else:
        print("❌ Failed to start Weaviate container.")
        print(f"Stderr: {result['stderr']}")

    # Display container statistics
    print("\n--- Weaviate Container Stats ---")
    stats_result = run_shell_command(f"docker stats {WEAVIATE_CONTAINER_NAME} --no-stream")
    print(stats_result["stdout"])
    if stats_result["stderr"]:
        print(f"Stderr: {stats_result['stderr']}")

    # --- 1. Setup LangChain Clients ---
    print("--- 1. Setting up AI clients ---")
    try:
        print(f"🌐 Connecting to HF Serverless Embeddings: {HF_API_EMBED_MODEL}")
        embeddings_model = HFServerlessEmbeddings(
            model_name=HF_API_EMBED_MODEL,
            api_key=os.environ["HUGGINGFACE_API_TOKEN"]
        )

        # Chat Model Setup
        print(f"🌐 Connecting to HF Serverless Chat: {HF_API_CHAT_MODEL}")
        # Using standard OpenAI client but pointing to HF URL
        chat_model = ChatOpenAI(
            model=HF_API_CHAT_MODEL,
            openai_api_key=os.environ["HUGGINGFACE_API_TOKEN"],
            #openai_api_base=f"{HF_API_ENDPOINT_BASE}/models/{HF_API_CHAT_MODEL}/v1",
            openai_api_base=f"{HF_API_ENDPOINT_BASE}/v1",
            temperature=0.1,
            max_tokens=1024
        )
        print("✅ AI clients initialized.")

    except Exception as e:
        print(f"❌ Failed to initialize AI clients. Please check your .env file or model names. Error: {e}")
        # Stop execution if clients fail to initialize
        raise


    # --- 2. Generate Embeddings ---
    print("\n--- 2. Generating embeddings for all documents ---")
    contents_to_embed = [doc['content'] for doc in documents_data]

    # Note: HF API might be slower or rate-limited for batch processing
    # If using HF API, we might want to add a small delay or process in smaller batches if it fails
    vector_embeddings = embeddings_model.embed_documents(contents_to_embed)
    if isinstance(vector_embeddings, dict):
        # If API returns a dict instead of list, that means an error (e.g. model is still loading)
        raise ValueError(f"HuggingFace API Error assumed: {vector_embeddings}")
    print(f"✅ Generated {len(vector_embeddings)} embeddings. Vector dimension: {len(vector_embeddings[0])}")

    # Add embeddings to our data
    for i, doc in enumerate(documents_data):
        doc['content_vector'] = vector_embeddings[i]

    # --- 3. Connect to Weaviate ---
    print("\n--- 3. Connecting to Weaviate ---")
    weaviate_client = weaviate.connect_to_local(
        host="localhost",
        port=WEAVIATE_HTTP_PORT,
        grpc_port=WEAVIATE_GRPC_PORT
    )

    if weaviate_client.is_ready():
        print("✅ Successfully connected to Weaviate.")
    else:
        print("❌ Failed to connect to Weaviate.")
        weaviate_client.close()
        raise ConnectionError("Could not connect to Weaviate instance.")

    # --- 4. Define and Create Weaviate Collection ---
    COLLECTION_NAME = "SimpleRAG"
    print(f"\n--- 4. Creating Weaviate collection: '{COLLECTION_NAME}' ---")

    # Delete collection if it already exists for a clean run
    if weaviate_client.collections.exists(COLLECTION_NAME):
        weaviate_client.collections.delete(COLLECTION_NAME)
        print(f"Deleted existing collection '{COLLECTION_NAME}'.")

    # Create new DB schema for our documents
    rag_collection = weaviate_client.collections.create(
        name=COLLECTION_NAME,
        properties=[
            wvc.config.Property(name="title", data_type=wvc.config.DataType.TEXT),
            wvc.config.Property(name="content", data_type=wvc.config.DataType.TEXT),
        ],
        # Deprecated config:
        # vectorizer_config=wvc.config.Configure.Vectorizer.none(),
        # vector_index_config=wvc.config.Configure.VectorIndex.hnsw(
        #     distance_metric=wvc.config.VectorDistances.COSINE
        # )
        # Changes:
        # - Renamed: vectorizer_config -> vector_config
        # - Replaced: Configure.Vectorizer.none() -> Configure.Vectors.self_provided()
        # - vector_index_config -> subargument of vector_config
        # New config for client v4.18.1:
        vector_config=wvc.config.Configure.Vectors.self_provided(
            vector_index_config=wvc.config.Configure.VectorIndex.hnsw(
                distance_metric=wvc.config.VectorDistances.COSINE
            )
        )
    )
    print(f"✅ Collection '{COLLECTION_NAME}' created successfully.")

    # --- 5. Batch-Insert Data ---
    print(f"\n--- 5. Ingesting {len(documents_data)} documents into Weaviate ---")

    # Use a context manager to automatically handle batching
    with rag_collection.batch.dynamic() as batch:
        for doc in documents_data:
            properties = {
                "title": doc["title"],
                "content": doc["content"]
            }
            batch.add_object(
                properties=properties,
                vector=doc["content_vector"],  # Use default vector
                uuid=generate_uuid5(doc["title"])  # Generate a consistent UUID based on the title
            )

    print(f"✅ Data ingestion complete. Total objects in collection: {len(rag_collection)}")

    # Close the client connection
    weaviate_client.close()

    # Re-connect to Weaviate for the experiment
    weaviate_client = weaviate.connect_to_local(
        host="localhost",
        port=WEAVIATE_HTTP_PORT,
        grpc_port=WEAVIATE_GRPC_PORT
    )
    rag_collection = weaviate_client.collections.get(COLLECTION_NAME)

    # --- Define Test Questions ---
    # test_questions = [
    #     {"topic": "Tech X Synergies", "question": "What are some effective synergies with Tech X?"},
    #     {"topic": "Holy Mantle Synergies", "question": "How does Holy Mantle interact with The Lost character?"},
    #     {"topic": "Guppy’s Head Synergies", "question": "What items enhance the fly generation from Guppy’s Head?"},
    #     {"topic": "Polyphemus Synergies", "question": "What benefits does combining Polyphemus with Brimstone provide?"},
    #     {"topic": "Mom's Knife Synergies", "question": "How does Mom’s Knife work with Brimstone?"},
    #     {"topic": "Sacred Heart Synergies", "question": "How does Sacred Heart enhance the effects of Godhead?"},
    #     {"topic": "Brimstone Synergies", "question": "What are the advantages of using Brimstone with Tammy’s Head?"}
    # ]

    # --- Create Mappings for Topic Validation ---
    # This mapping links each document title to a topic index (0-4)
    # It assumes documents_data is defined in a previous cell and grouped by 5.
    # title_to_topic_index = {doc['title']: i // 5 for i, doc in enumerate(documents_data)}
    # This mapping links the topic name from our test questions to the same index
    # topic_name_to_index = {q['topic']: i for i, q in enumerate(test_questions)}


    # --- Define LangChain Chains ---

    # 1. Chain for Query Expansion
    expansion_prompt = ChatPromptTemplate.from_template(
        "You are an expert in information retrieval. "
        "Please rephrase the following user query to be more descriptive and detailed, "
        "making it suitable for a vector database search. "
        "Return only the rephrased query, without any additional text, headers, or explanations. "
        "\n\nOriginal Query: '{query}'\n\nRephrased Query:"
    )
    query_expansion_chain = expansion_prompt | chat_model | StrOutputParser()

    # 2. Chain for Final Answer Generation (with RAG context)
    generation_prompt = ChatPromptTemplate.from_template(
        "You are a factual assistant. "
        "Your task is to answer the user's question based only on the provided context, "
        "do not use common knowledge, do not correct mistakes in provided context. "
        "Synthesize the information from the context into a concise, bullet-point summary. "
        "Focus on specific details like names, numbers, and technical terms mentioned in the context. "
        "If the context does not contain the information needed to answer the question, "
        "you must state: 'The provided context does not contain the answer to this question.' "
        "\n\nContext:\n{context}\n\nQuestion: {question}"
    )
    answer_generation_chain = generation_prompt | chat_model | StrOutputParser()
    return embeddings_model, rag_collection, query_expansion_chain, answer_generation_chain, weaviate_client

st.title("The Binding of Isaac Synergies: RAG-powered Q&A Bot")

response = "Waiting for your question..."

embeddings_model, rag_collection, query_expansion_chain, answer_generation_chain, weaviate_client = load_model()
# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
# React to user input
if prompt := st.chat_input("What is up?"):
    # Display user message in chat message container
    with st.chat_message("user"):
        st.markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 1. Expand the query
    expanded_query = query_expansion_chain.invoke({"query": prompt})
    display((f"**Rephrased Query for Search:** {expanded_query}"))

    # --- RAG Pipeline ---

    # Embed Expanded Query
    query_embedding = embeddings_model.embed_query(expanded_query)

    # Retrieve Documents from Weaviate
    retrieved_objects = rag_collection.query.near_vector(
        near_vector=query_embedding,
        limit=5,
        return_metadata=wvc.query.MetadataQuery(distance=True)
    )

    retrieved_docs_content = [obj.properties['content'] for obj in retrieved_objects.objects]
    context_for_llm = "\n\n---\n\n".join(retrieved_docs_content)


    # Generate Final Answer using RAG
    final_answer = answer_generation_chain.invoke({
        "context": context_for_llm,
        "question": prompt
    })
    display((f"**Answer to the original query, with RAG:**\n{final_answer}"))

    response = f"Answer: {final_answer}"
# Display assistant response in chat message container
with st.chat_message("assistant"):
    st.markdown(response)
# Add assistant response to chat history
st.session_state.messages.append({"role": "assistant", "content": response})



exit_app = st.sidebar.button("Shut Down")
if exit_app:
    # Give a bit of delay for user experience
    time.sleep(3)
    # Close streamlit browser tab
    keyboard.press_and_release('ctrl+w')
    # Terminate streamlit python process
    pid = os.getpid()
    p = psutil.Process(pid)
    p.terminate()
    # Close the client connection
    weaviate_client.close()
    print(f"--- Stopping and removing container '{"simple-rag-weaviate"}' ---")
    cleanup_command = f"docker stop {"simple-rag-weaviate"} && docker rm {"simple-rag-weaviate" }"
    result = run_shell_command(cleanup_command)

    if result["success"]:
        print(f"✅ Container '{result['stdout']}' stopped and removed successfully.")
    else:
        print(f"❌ Failed to clean up container. It might have already been stopped.")
        print(f"Stderr: {result['stderr']}")

    print("\n--- Docker container status after cleanup ---")
    ps_result = run_shell_command(f"docker ps -a | grep {"simple-rag-weaviate"}")
    if not ps_result["stdout"]:
        print("✅ No container found. Cleanup confirmed.")
    else:
        print("⚠️ Container still exists:")
        print(ps_result["stdout"])