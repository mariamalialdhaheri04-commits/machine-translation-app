import json
import pickle
import re
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.sequence import pad_sequences

class CompatibleEmbedding(tf.keras.layers.Embedding):
    """Loads models saved by newer Keras versions."""

    def __init__(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        super().__init__(*args, **kwargs)

# Location of this project and the saved model folder
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved_model"


def clean_text(text):
    """
    Clean text exactly like the training notebook.
    """
    text = str(text).lower()
    text = re.sub(r"[^a-zA-ZÀ-ÿ?.!,¿']+", " ", text)
    text = text.strip()
    return text


class Translator:
    def __init__(self):
        self.load_files()
        self.build_inference_models()

    def load_files(self):
        """
        Load the trained model, tokenizers, and configuration.
        """
        model_path = MODEL_DIR / "translation_model_compatible.keras"
        english_tokenizer_path = MODEL_DIR / "english_tokenizer.pkl"
        french_tokenizer_path = MODEL_DIR / "french_tokenizer.pkl"
        config_path = MODEL_DIR / "config.json"

        required_files = [
            model_path,
            english_tokenizer_path,
            french_tokenizer_path,
            config_path,
        ]

        for file_path in required_files:
            if not file_path.exists():
                raise FileNotFoundError(
                    f"Required file was not found: {file_path}"
                )

        self.training_model = tf.keras.models.load_model(
            model_path,
            compile=False,
        )

        with open(english_tokenizer_path, "rb") as file:
            self.english_tokenizer = pickle.load(file)

        with open(french_tokenizer_path, "rb") as file:
            self.french_tokenizer = pickle.load(file)

        with open(config_path, "r", encoding="utf-8") as file:
            config = json.load(file)

        self.max_english_len = int(config["max_english_len"])
        self.max_french_len = int(config["max_french_len"])
        self.latent_dim = int(config["latent_dim"])

        self.reverse_french_word_index = {
            index: word
            for word, index in self.french_tokenizer.word_index.items()
        }

    def build_inference_models(self):
        """
        Rebuild the encoder and decoder models used for translation.
        """
        encoder_inputs = self.training_model.inputs[0]

        embedding_layers = [
            layer
            for layer in self.training_model.layers
            if isinstance(layer, tf.keras.layers.Embedding)
        ]

        lstm_layers = [
            layer
            for layer in self.training_model.layers
            if isinstance(layer, tf.keras.layers.LSTM)
        ]

        dense_layers = [
            layer
            for layer in self.training_model.layers
            if isinstance(layer, tf.keras.layers.Dense)
        ]

        if len(embedding_layers) < 2:
            raise RuntimeError(
                "Could not find both embedding layers in the model."
            )

        if len(lstm_layers) < 2:
            raise RuntimeError(
                "Could not find both LSTM layers in the model."
            )

        if not dense_layers:
            raise RuntimeError(
                "Could not find the output Dense layer."
            )

        encoder_embedding_layer = embedding_layers[0]
        decoder_embedding_layer = embedding_layers[1]

        encoder_lstm = lstm_layers[0]
        decoder_lstm = lstm_layers[1]

        decoder_dense = dense_layers[-1]

        encoder_embedding = encoder_embedding_layer(encoder_inputs)

        _, state_h, state_c = encoder_lstm(encoder_embedding)

        self.encoder_model = Model(
            encoder_inputs,
            [state_h, state_c],
        )

        decoder_state_input_h = Input(
            shape=(self.latent_dim,)
        )

        decoder_state_input_c = Input(
            shape=(self.latent_dim,)
        )

        decoder_single_input = Input(shape=(1,))

        decoder_single_embedding = decoder_embedding_layer(
            decoder_single_input
        )

        decoder_outputs, state_h, state_c = decoder_lstm(
            decoder_single_embedding,
            initial_state=[
                decoder_state_input_h,
                decoder_state_input_c,
            ],
        )

        decoder_outputs = decoder_dense(decoder_outputs)

        self.decoder_model = Model(
            [
                decoder_single_input,
                decoder_state_input_h,
                decoder_state_input_c,
            ],
            [
                decoder_outputs,
                state_h,
                state_c,
            ],
        )

    def translate(self, sentence):
        """
        Translate one English sentence into French.
        """
        sentence = clean_text(sentence)

        if not sentence:
            raise ValueError("Please enter an English sentence.")

        sequence = self.english_tokenizer.texts_to_sequences(
            [sentence]
        )

        if not sequence or not sequence[0]:
            raise ValueError(
                "The model does not recognize any words in this sentence."
            )

        sequence = pad_sequences(
            sequence,
            maxlen=self.max_english_len,
            padding="post",
        )

        states_value = self.encoder_model.predict(
            sequence,
            verbose=0,
        )

        start_token = self.french_tokenizer.word_index.get(
            "startseq"
        )

        if start_token is None:
            raise RuntimeError(
                "The startseq token is missing from the tokenizer."
            )

        target_sequence = np.array([[start_token]])

        decoded_words = []

        for _ in range(self.max_french_len):
            output_tokens, state_h, state_c = (
                self.decoder_model.predict(
                    [target_sequence] + states_value,
                    verbose=0,
                )
            )

            sampled_token_index = int(
                np.argmax(output_tokens[0, -1, :])
            )

            sampled_word = (
                self.reverse_french_word_index.get(
                    sampled_token_index,
                    "",
                )
            )

            if sampled_word in {"", "endseq"}:
                break

            decoded_words.append(sampled_word)

            target_sequence = np.array(
                [[sampled_token_index]]
            )

            states_value = [state_h, state_c]

        translation = " ".join(decoded_words).strip()

        if not translation:
            return "The model could not generate a translation."

        return translation