import requests


def get_feature_explanation(
    gemma_model_id: str,
    sae_id: str,
    feature_id: int,
) -> str:
    """
    Retrieve an explanation for a given feature from the NeuronPedia API.

    Args:
        feature_id (int): The ID of the feature to retrieve.

    Returns:
        str: The explanation for the feature.

    Raises:
        requests.exceptions.RequestException: If the request fails.
    """
    url = f"https://www.neuronpedia.org/api/feature/{gemma_model_id}/{sae_id}/{feature_id}"
    try:
        # Perform a GET request to the URL
        response = requests.get(url)

        # Check if the request was successful
        if response.status_code == 200:
            # Parse the JSON response
            data = response.json()
            return data["explanations"][0]["description"]
        else:
            raise requests.exceptions.RequestException(
                f"Failed to retrieve data. Status code: {response.status_code}"
            )
    except requests.exceptions.RequestException as e:
        print("An error occurred:", e)
