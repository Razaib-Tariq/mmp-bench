# Evaluating Deepfake Impersonation Defenses Along the Attack Pipeline

Three tools for checking whether a person in a call, a reposted video, or a VR session is who they claim to be.

| Folder | Tool |
|---|---|
| `lipsync/` | Flags lip-sync deepfakes by comparing lip reading with speech recognition and lip synchrony, with no training on fakes. |
| `provenance/` | Signs media with C2PA content credentials and verifies them, recovering stripped manifests by audio fingerprint and reporting integrity clashes between a camera-capture claim and an AI watermark. |
| `motion/` | Flags an impostor in VR from head and hand motion against an enrolled user, with a threshold set for a target false-alarm rate. |

Each folder has its own README with installation, data and usage.
