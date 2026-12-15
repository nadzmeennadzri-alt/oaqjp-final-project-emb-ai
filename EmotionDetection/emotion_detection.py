"""Emotion detection using the Watson NLP library."""
import json
import requests


def emotion_detector(text_to_analyze):
    """Return the five emotion scores and the dominant emotion for a text."""
    url = ('https://sn-watson-emotion.labs.skills.network/v1/'
           'watson.runtime.nlp.v1/NlpService/EmotionPredict')
    headers = {"grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"}
    input_json = {"raw_document": {"text": text_to_analyze}}
    response = requests.post(url, json=input_json, headers=headers, timeout=30)
    names = ('anger', 'disgust', 'fear', 'joy', 'sadness')

    if response.status_code == 400:
        result = {name: None for name in names}
        result['dominant_emotion'] = None
        return result

    formatted_response = json.loads(response.text)
    emotions = formatted_response['emotionPredictions'][0]['emotion']
    result = {name: emotions[name] for name in names}
    result['dominant_emotion'] = max(result, key=result.get)
    return result
