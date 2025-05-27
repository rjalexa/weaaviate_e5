# Weaviate with Multilingual E5-Large Model Setup

This guide provides instructions on how to set up a Weaviate instance with the `text2vec-transformers` module, using the `multilingual-e5-large` model for vectorization. It also includes steps to run health checks and performance load tests.

## Prerequisites

Before you begin, ensure you have the following installed:

*   **Docker and Docker Compose (V2)**: Required to run Weaviate and the transformer model services.
*   **Poetry**: For managing Python dependencies and running the test scripts.
*   **Python 3.8+**: The test scripts are written in Python.

## Server Setup

The Weaviate and multilingual-e5-large transformer services are defined in the `docker-compose.yml` file.

1.  **Start the Services**:
    Use Docker Compose to build and start the Weaviate and transformer services. The `--build` flag ensures the transformer model Docker image is built from the `multilingual-e5-large.Dockerfile`, and the `-d` flag runs them in detached mode.
    ```bash
    docker compose up --build -d
    ```
    This command will:
    *   Create a Docker network (default: `weaaviate_e5_default`) for the services to communicate.
    *   Create a Docker volume (`weaviate_data`) to persist Weaviate's data.
    *   Start the `weaviate` service (exposed on `localhost:8091` for HTTP and `localhost:50091` for gRPC).
    *   Start the `multilingual-e5-transformers` service (exposed on `localhost:8092`).

    **Note on Docker Network and Volumes**:
    The `docker-compose.yml` file automatically sets up a Docker network for `weaviate` and `multilingual-e5-transformers` to communicate internally using their service names (e.g., `http://multilingual-e5-transformers:8080`). A named volume (`weaviate_data`) is used to ensure that your Weaviate data persists even if the containers are stopped or removed.

## Customizing Ports

The default ports for Weaviate and the transformer service can be easily customized using a `.env` file.

1.  **Create a `.env` file**: Copy the provided `.env.example` file to `.env` in the root directory of the project:
    ```bash
    cp .env.example .env
    ```
2.  **Define port variables**: Open the newly created `.env` file and adjust the port numbers as desired. The `.env.example` file contains the default values:

    ```
    WEAVIATE_HTTP_PORT=8091
    WEAVIATE_GRPC_PORT=50091
    TRANSFORMER_PORT=8092
    ```

    *   `WEAVIATE_HTTP_PORT`: The HTTP port for the Weaviate instance.
    *   `WEAVIATE_GRPC_PORT`: The gRPC port for the Weaviate instance.
    *   `TRANSFORMER_PORT`: The port for the multilingual-e5-large transformer service.

    If the `.env` file or these variables are not set, the system will default to the values specified above.

## Running Tests

There are two main test scripts:

1.  **`test_weaviate_setup.py`**: Checks the health of both services and verifies basic functionality (schema creation, data addition, semantic search).
2.  **`load_test_weaviate.py`**: Performs a load test to measure the rate of object inserts with embeddings.

Before running the tests, ensure your Python environment is set up with Poetry:

```bash
poetry install
```

### 1. Health Check and Basic Functionality Test

Run this script to ensure all services are healthy and the basic Weaviate setup (including schema creation) is functional. This script will create the `Article` and `LoadTestDoc` schemas in Weaviate.

```bash
poetry run python test_weaviate_setup.py
```

### 2. Load Test

After the setup test passes, you can run the load test to evaluate performance. This script will add a specified number of documents to the `LoadTestDoc` schema and report the embeddings/second rate.

```bash
poetry run python load_test_weaviate.py
```

### Important Note on Multilingual E5-Large Model Prefix

The `multilingual-e5-large` model often requires a specific prefix for the input text to generate optimal embeddings. For general text passages, it's recommended to prefix the text with `"passage: "`. For queries, the prefix `"query: "` is typically used.

The current setup and test scripts are configured to handle this automatically where necessary for the Weaviate integration. When adding data to Weaviate, the `text2vec-transformers` module handles the prefixing internally based on its configuration.

## Cleaning Up

To stop and remove the Docker containers, networks, and volumes:

```bash
docker compose down -v
```
The `-v` flag ensures that the `weaviate_data` volume is also removed, clearing all persisted Weaviate data.
