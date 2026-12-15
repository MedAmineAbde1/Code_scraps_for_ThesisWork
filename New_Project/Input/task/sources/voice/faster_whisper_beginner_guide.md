# Faster-Whisper: A Beginner's Guide

A simple introduction to installing faster-whisper, transcribing audio,
and understanding its main classes, objects, and parameters.

## 1. What is faster-whisper?

**Speech-to-Text (STT)**, also called **Automatic Speech Recognition
(ASR)**, means converting spoken audio into written text.

Faster-whisper is a Python library that runs the Whisper
speech-recognition model using an optimized engine called CTranslate2.

``` text
Audio file
    |
    v
faster-whisper
    |
    v
Whisper AI model
    |
    v
Transcription (text + timestamps)
```

Faster-whisper is open source. When you run it locally, you do not need
an API key or pay per transcription. If you run it on a cloud machine,
you pay for that machine's computing resources.

Project: https://github.com/SYSTRAN/faster-whisper

## 2. Install it

Create a project folder:

``` bash
mkdir whisper-project
cd whisper-project
```

Create and activate a virtual environment.

**Windows:**

``` bash
python -m venv venv
venv\\Scripts\\activate
```

**Linux / macOS:**

``` bash
python -m venv venv
source venv/bin/activate
```

Install the library:

``` bash
pip install faster-whisper
```

Your project can look like this:

``` text
whisper-project/
├── venv/
├── main.py
└── audio.mp3
```

The first time you load a model, faster-whisper will usually download
its model files. It can reuse them on later runs.

## 3. Your first transcription

Put this in `main.py`:

``` python
from faster_whisper import WhisperModel

# Load the AI model
model = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8"
)

# Transcribe the audio
segments, info = model.transcribe("audio.mp3")

# Print the recognized text
for segment in segments:
    print(segment.text)
```

Run it:

``` bash
python main.py
```

## 4. The key concepts

### Model

A **model** is the trained AI that recognizes speech.

Faster-whisper supports model sizes such as:

  Model        General description
  ------------ -----------------------------------------------
  `tiny`       Smallest and fastest; generally less accurate
  `base`       Small and relatively fast
  `small`      A balance of speed and accuracy
  `medium`     Larger and generally more accurate
  `large-v3`   Large, high-capability model
  `turbo`      A speed-optimized large model

Larger models generally need more memory and computing power. The best
choice depends on your hardware, language, and accuracy needs.

### Class and object

A **class** is a blueprint. An **object** is an instance made from that
blueprint.

`WhisperModel` is a class. This line creates a model object:

``` python
model = WhisperModel("base")
```

-   `WhisperModel` --- the class.
-   `"base"` --- the model size argument.
-   `model` --- the object you can use.

### Device

The `device` setting tells the model where to run:

``` python
device="cpu"
```

Uses your computer's processor.

``` python
device="cuda"
```

Uses a compatible NVIDIA GPU with the required CUDA setup.

For a first experiment, CPU is often the simplest option.

### Compute type

`compute_type` controls the numerical format used for model
calculations. It affects speed, memory use, and hardware compatibility.

Common choices include:

  Compute type     Simple description
  ---------------- -----------------------------------------------------------
  `int8`           Lower-precision integer calculations; often useful on CPU
  `float16`        Half-precision floating point; common on supported GPUs
  `float32`        Full-precision floating point
  `int8_float16`   Mixed integer and half-precision computation

A common CPU starting point is `int8`. A common compatible NVIDIA GPU
starting point is `float16`.

## 5. The `transcribe()` method

A **method** is a function that belongs to an object.

``` python
segments, info = model.transcribe("audio.mp3")
```

Here:

-   `model` is the object.
-   `transcribe()` is its method.
-   `"audio.mp3"` is the audio file argument.
-   `segments` and `info` are the two returned values.

The transcription is processed as you iterate over `segments`.

### Segments

A **segment** is a portion of the recognized speech. Each segment has
text and timing information.

``` python
for segment in segments:
    print(segment.text)
    print(segment.start)
    print(segment.end)
```

Useful segment attributes:

  -----------------------------------------------------------------------
  Attribute                           Meaning
  ----------------------------------- -----------------------------------
  `segment.text`                      Recognized text for this segment

  `segment.start`                     Segment start time, in seconds

  `segment.end`                       Segment end time, in seconds

  `segment.id`                        Segment identifier

  `segment.avg_logprob`               Average log probability from
                                      decoding; not a simple confidence
                                      percentage

  `segment.no_speech_prob`            Model estimate associated with the
                                      possibility that the segment
                                      contains no speech
  -----------------------------------------------------------------------

Timestamps are useful for subtitles and syncing text with audio or
video.

### Generators

`segments` is an iterable generator rather than an ordinary, fully
populated list.

A generator yields results as you request them. The usual way to read it
is:

``` python
for segment in segments:
    print(segment.text)
```

This also means that once you have consumed a generator, you generally
cannot loop over it again to get the same results. If you need to use
the results more than once, store them:

``` python
segments = list(segments)
```

## 6. The `info` object

The second returned value contains information about the audio and
transcription.

``` python
segments, info = model.transcribe("audio.mp3")

print(info.language)
print(info.language_probability)
print(info.duration)
```

Useful attributes include:

  -----------------------------------------------------------------------
  Attribute                           Meaning
  ----------------------------------- -----------------------------------
  `info.language`                     Detected or specified language code

  `info.language_probability`         Model's probability estimate for
                                      the detected language

  `info.duration`                     Original audio duration, in seconds

  `info.duration_after_vad`           Duration after voice-activity
                                      filtering, when applicable
  -----------------------------------------------------------------------

For example, `en` is English and `de` is German.

## 7. Useful `transcribe()` parameters

You do not need to memorize every parameter. Start with these.

### `language`

Tell the model which language is spoken:

``` python
segments, info = model.transcribe(
    "audio.mp3",
    language="en"
)
```

Examples: `"en"` for English, `"de"` for German, `"fr"` for French.

If you omit `language`, the model attempts to detect it.

### `task`

Choose whether to transcribe or translate:

``` python
task="transcribe"
```

Recognizes speech in its original language.

``` python
task="translate"
```

Translates speech into English.

### `beam_size`

Controls the number of candidate sequences considered during decoding:

``` python
segments, info = model.transcribe(
    "audio.mp3",
    beam_size=5
)
```

A larger beam size can sometimes improve results, but may take more
time. The default is 5.

### `vad_filter`

VAD means **Voice Activity Detection**. It helps identify speech and
filter out sections of silence.

``` python
segments, info = model.transcribe(
    "audio.mp3",
    vad_filter=True
)
```

This can be helpful for recordings with long silent sections.

### `word_timestamps`

By default, segments have timestamps. To request timestamps for
individual words:

``` python
segments, info = model.transcribe(
    "audio.mp3",
    word_timestamps=True
)

for segment in segments:
    for word in segment.words:
        print(word.word, word.start, word.end)
```

Word timestamps are useful for word-level subtitles and audio
synchronization.

## 8. Other important classes

  -----------------------------------------------------------------------
  Class                               What it does
  ----------------------------------- -----------------------------------
  `WhisperModel`                      Loads and manages the
                                      speech-recognition model

  `BatchedInferencePipeline`          Provides batched transcription
                                      using a model

  `Segment`                           Represents a piece of transcribed
                                      speech

  `Word`                              Represents an individual word and
                                      its timing

  `TranscriptionInfo`                 Holds information about the audio
                                      and transcription

  `TranscriptionOptions`              Represents transcription settings
  -----------------------------------------------------------------------

You normally do not create `Segment`, `Word`, or `TranscriptionInfo`
objects yourself. The library returns them.

### Batched inference

Batching can improve throughput when processing audio in chunks,
particularly on suitable GPUs. It can also use more memory.

``` python
from faster_whisper import WhisperModel, BatchedInferencePipeline

model = WhisperModel(
    "small",
    device="cuda",
    compute_type="float16"
)

batched_model = BatchedInferencePipeline(model=model)

segments, info = batched_model.transcribe(
    "audio.mp3",
    batch_size=8
)

for segment in segments:
    print(segment.text)
```

Use a compatible GPU configuration for this example. For a CPU-only
computer, start with the simpler `WhisperModel` example.

## 9. A complete small transcription program

This program prints the detected language, displays segment timestamps,
and saves the text to a file.

``` python
from faster_whisper import WhisperModel

# 1. Load the model
model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8"
)

# 2. Start transcription
segments, info = model.transcribe(
    "audio.mp3",
    beam_size=5,
    vad_filter=True,
    word_timestamps=False
)

# 3. Display audio information
print("Language:", info.language)
print("Duration:", info.duration)

# 4. Save the transcription
with open("transcription.txt", "w", encoding="utf-8") as file:
    for segment in segments:
        text = segment.text

        print(f"[{segment.start:.2f}s - {segment.end:.2f}s] {text}")
        file.write(text + "\\n")

print("Transcription completed!")
```

## 10. Quick terminology reference

  Term           Simple explanation
  -------------- -------------------------------------------------------
  Library        Reusable code made by other developers
  Model          The trained AI that recognizes speech
  Class          A blueprint used to create objects
  Object         An instance created from a class
  Method         A function belonging to an object
  Attribute      A piece of information belonging to an object
  Parameter      A named option accepted by a function or method
  Argument       A value supplied when calling a function or method
  Generator      Produces values as you iterate over it
  Segment        A piece of transcribed speech
  Word           An individual recognized word
  Timestamp      A time position in the audio
  VAD            Voice Activity Detection; identifies speech regions
  Beam size      Controls the number of decoding candidates considered
  Batch size     Controls how many chunks are processed together
  Compute type   Numerical precision used for calculations
  Device         The hardware used, such as CPU or GPU
  STT            Speech-to-Text
  ASR            Automatic Speech Recognition

## 11. What to learn next

A useful learning order is:

1.  Transcribe one audio file.
2.  Understand segments and their text.
3.  Work with segment timestamps.
4.  Enable and inspect word timestamps.
5.  Experiment with VAD.
6.  Process multiple files.
7.  Learn batching when you need more throughput.
8.  Build an API with FastAPI if you want other applications to send
    audio to your transcription service.

A simple application architecture might look like this:

``` text
Your application
       |
       v
Audio upload
       |
       v
Python backend
       |
       v
faster-whisper
       |
       v
Whisper model
       |
       v
Transcription
       |
       v
JSON response
       |
       v
Your application
```

## 12. The four things to remember

If you remember only four things, remember these:

-   `WhisperModel` --- loads the AI model.
-   `transcribe()` --- processes the audio.
-   `segments` --- contains the recognized speech, usually piece by
    piece.
-   `info` --- contains information about the audio and transcription.

You do not need to memorize every class or parameter. Start with these
four concepts, experiment with a few audio files, and add features as
you need them.

## Official reference

-   [faster-whisper GitHub repository and
    README](https://github.com/SYSTRAN/faster-whisper)
