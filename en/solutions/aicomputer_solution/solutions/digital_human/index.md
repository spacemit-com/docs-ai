---
title: Digital Human
sidebar_position: 6
---

# Digital Human

**Use cases**　Product presentations, showroom announcements, and course production can use a digital human. When the script changes, a new voice track can generate an updated video.

**Overview**　Avatar uses recorded or synthesized speech to drive a character's lip movements. A character-specific model generates matching mouth frames, which are combined with the character image and audio into a video on SpacemiT K3.

**Features**

![Digital human product flow](../../../static/aicomputer_solution/digital_human_product.png)

- Includes two characters, Han Jie and SpacemiT Xiaoge, each with a dedicated lip-sync model and 750 frames of visual assets
- SpacemiT EP accelerates lip generation and the hardware encoder produces video. Rendering runs at about 29 FPS on K3 Bianbu, above the 25 FPS output rate.
- Accepts 16 kHz mono WAV audio and outputs MP4 with audio or PNG image sequences, with command-line, Python, and C++ interfaces

**Related resources**

- [Digital human user guide](user_guide.md)
- [Avatar component source](https://github.com/spacemit-com/model-zoo-avatar)
