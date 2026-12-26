"""Page strings in Italian and English; the page follows ``conversation.language`` (SPEC 8)."""

from __future__ import annotations

DEFAULT_LANGUAGE = "en"

EN: dict[str, str] = {
    "no_pin": "No operator PIN is set. Set the PIN with the installer or the CLI.",
    "err_busy": "Busy checking another PIN. Try again in a moment.",
    "err_bad_host": "Host not accepted.",
    "title": "RoboEmot",
    "dialog_cancel": "Cancel",
    "dialog_confirm": "Confirm",
    "dialog_retry_in": "Try again in {n} s.",
    "confirm_merge": "Merge {drop} into {keep}? This cannot be undone.",
    "theme": "Theme",
    "theme_auto": "Auto",
    "theme_light": "Light",
    "theme_dark": "Dark",
    "theme_high_contrast": "Contrast",
    "loading": "Loading...",
    "notice_dismiss": "Dismiss",
    "retry": "Try again",
    "named_action": "{action}: {name}",
    "table_actions": "Actions",
    "table_kind_status": "Kind and status",
    "table_kind_origin": "Kind and origin",
    "table_secret_status": "Status",
    "table_secret_used_by": "Used by",
    "stale_since": "Last updated at {at}. Trying again.",
    "login_title": "Operator login",
    "pin": "PIN",
    "login": "Log in",
    "logout": "Log out",
    "tabs_label": "Sections",
    "tab_enroll": "Enrollment",
    "tab_registry": "Registry",
    "tab_catalogue": "Catalogue",
    "tab_debug": "Diagnostics",
    "tab_live": "Live",
    "live_title": "Inner state",
    "live_intro": (
        "What the robot is doing right now. This tab updates while it is open and in "
        "view; nothing is stored."
    ),
    "live_disabled_title": "The Live tab is off",
    "live_disabled_body": (
        "It shows who the robot sees, so it is off by default. To turn it on, open "
        "Settings, find webui.live.enabled and switch it on. It applies at once, with "
        "no restart."
    ),
    "live_mood": "Mood",
    "live_valence": "Valence",
    "live_arousal": "Arousal",
    "live_intensity": "Intensity",
    "live_energy": "Energy",
    "live_circ_awake": "awake",
    "live_circ_drowsy": "drowsy",
    "live_circ_resting": "resting",
    "live_circ_reason_nap": "a nap: nobody seen or heard for a while",
    "live_circ_reason_quiet_hours": "quiet hours",
    "live_circ_reason_sleepiness": "sleepy",
    "live_circ_reason_hold": "held by an app",
    "live_circ_off": "Circadian rhythm is off.",
    "live_nap_next": "Next nap",
    "live_nap_in": "in {n}",
    "live_nap_held": "due, someone is here",
    "live_quiet": "Quiet hours",
    "live_quiet_active": "on",
    "live_quiet_starts": "start in {n}",
    "live_quiet_ends": "end in {n}",
    "live_modes": "Modes",
    "live_motors_on": "Motors on",
    "live_motors_off": "Motors off",
    "live_rest_napping": "Napping",
    "live_rest_resting": "Resting",
    "live_rest_drowsy": "Drowsy",
    "live_alone": "Alone: holding still",
    "live_online": "Online",
    "live_offline": "Offline",
    "live_audio_egress": "Microphone audio may leave the robot (realtime route)",
    "live_paused": "Paused while the motors are off",
    "live_paused_none": "Nothing paused",
    "live_part_app_tick": "behaviour",
    "live_part_vision": "vision",
    "live_part_light_reader": "light reader",
    "live_part_listener": "listening",
    "live_part_microphone": "microphone",
    "live_in_view": "People in view",
    "live_persona": "Personality",
    "live_conversation": "Conversation",
    "live_phase_idle": "Idle",
    "live_phase_listening": "Listening",
    "live_phase_thinking": "Thinking",
    "live_phase_speaking": "Speaking",
    "live_activity": "What's happening",
    "live_activity_now": "Now",
    "live_activity_recent": "Last decisions, newest first",
    "live_activity_empty": "Nothing to explain yet.",
    "live_activity_note": (
        "Reasons and numbers. While the radio plays and the live transcript is on, also the "
        "words the robot or the server heard but did not answer, from anyone in the room or "
        "the radio; kept in memory while this tab is on."
    ),
    "live_activity_count": "x{n}",
    "live_status_asleep": "Motors off",
    "live_status_answering": "Answering",
    "live_status_cut": "Cut off by a barge-in",
    "live_status_waiting": "Waiting for the answer",
    "live_status_sending": "Sending what you said to the cloud",
    "live_status_listening": "Listening",
    "live_status_offline": "Offline: the network is down",
    "live_status_cloud_down": "Cloud voice down",
    "live_status_napping": "Napping: nobody seen or heard for a while",
    "live_status_resting": "Resting (circadian rhythm)",
    "live_status_alone": "Alone: nobody seen or heard, holding still",
    "live_status_idle": "Idle",
    "live_note_offline": "The network is down.",
    "live_note_cloud_down": "The cloud voice is down ({reason}).",
    "live_yes": "yes",
    "live_no": "no",
    "live_none": "-",
    "live_ev_unknown": "{kind}: {reason}",
    "live_ev_cue_fallback": "Fallback sound: {why}",
    "live_ev_cue_not_heard": "Did-not-get-it sound: {why}",
    "live_ev_cue_offline": "Offline sound: {why}",
    "live_ev_cue_listening": "Listening blip: {why}",
    "live_why_offline": "the network is down",
    "live_why_no_transcript": "the cloud did not send back what you said",
    "live_why_audio_sent": "what you said went to the cloud",
    "live_why_no_voice": "the cloud voice could not answer and there is no local voice",
    "live_why_no_route": "no route could answer",
    "live_why_error": "the turn failed",
    "live_why_no_text": "the answer had no words",
    "live_why_realtime_lost": "the cloud session was lost during the answer",
    "live_fail_refused": "the cloud refused the answer ({detail})",
    "live_fail_closed": "the cloud session closed ({detail})",
    "live_fail_no_session": "no cloud session ({detail})",
    "live_fail_not_ready": "the cloud voice was not ready ({detail})",
    "live_fail_exception": "the turn failed ({detail})",
    "live_ev_reset_after": "session reset ({reset})",
    "live_res_disabled": "not played: cues are off",
    "live_res_muted": "not played: asleep or paused",
    "live_res_unsupported": "not played: this robot has no such cue",
    "live_res_sound_dropped": "gesture only: the speaker dropped the sound",
    "live_res_sound_skipped": "gesture only: someone was speaking",
    "live_res_skipped": "not played: someone was speaking",
    "live_res_dropped": "not played: the speaker was busy",
    "live_res_gesture_only": "gesture only: the robot asks in its own words",
    "live_ev_unanswered_no_window": "Not answered: no wake word",
    "live_ev_unanswered_other_speaker": "Not answered: someone else spoke after the wake word",
    "live_ev_unanswered_no_face_at_voice": "Not answered: the voice did not come from a face",
    "live_ev_unanswered_not_facing": (
        "Not answered: not facing the robot (head turned {yaw_deg} deg, limit {limit_deg} deg)"
    ),
    "live_ev_unanswered_not_facing_busy": "Not answered: CPU busy, the head turn was not trusted",
    "live_ev_unanswered_not_facing_none": (
        "Not answered: not facing the robot (no head turn measured)"
    ),
    "live_ev_unanswered_no_facing_data": "Not answered: no facing data (no head turn measured)",
    "live_ev_unanswered_music": "Not answered: music is playing, the wake word is needed",
    "live_ev_unanswered_media": (
        "Not answered: the radio is playing and the wake word was not heard (nor, where the "
        "policy allows it, a voice from a face looking at the robot)"
    ),
    "live_ev_unanswered_media_unconfirmed": (
        "Not answered: the radio is playing and the server's words held no wake word"
    ),
    "live_ev_heard": "the server heard: “{heard}”",
    "live_ev_heard_local": "the robot heard: “{heard}”",
    "live_ev_unanswered_skipped": (
        "Not answered: the cloud model skipped it (conversation: {conversation})"
    ),
    "live_ev_unanswered_skipped_late": (
        "Cut: the cloud model skipped it after it began to answer (conversation: {conversation})"
    ),
    "live_ev_unanswered_stop_consumed": (
        "Not answered: it was the stop that already stopped the robot"
    ),
    "live_ev_unanswered_replaced": "Not answered: newer speech took its place",
    "live_conv_none": "none",
    "live_conv_in_progress": "in progress",
    "live_conv_addressed": "addressed",
    "live_ev_bargein_cut": (
        "Cut by a barge-in (confirmed by {confirmed}): level {level_db} dB, robot playing "
        "{robot_playing}, head moving {moving}, echo {echo_corr}"
    ),
    "live_ev_bargein_cut_own": (
        "Speech over the robot's own sound (a hum or a cue) cut that sound (confirmed by "
        "{confirmed}): level {level_db} dB, echo {echo_corr}"
    ),
    "live_ev_bargein_released": (
        "Voice lowered, then released ({released_by}): level {level_db} dB, robot playing "
        "{robot_playing}, echo {echo_corr}"
    ),
    "live_ev_bargein_released_noduck": (
        "Speech over the robot, not enough to cut it ({released_by}): level {level_db} dB, "
        "robot playing {robot_playing}, echo {echo_corr}"
    ),
    "live_ev_session_reset": "Cloud session reset: {why}",
    "live_reset_pending_calls": "a tool call was left open (function_call_output_pending)",
    "live_reset_expired": "an old answer never started",
    "live_reset_input_reset": "the audio input fell out of step",
    "live_ev_session_reconnected": "Cloud session reconnected",
    "live_ev_session_connect_failed": "Cloud connection failed ({why})",
    "live_ev_session_lost": "Cloud session lost ({why})",
    "live_ev_session_server_error": "Cloud server error: {code}",
    "live_ev_session_go_away": "Cloud session ending: reconnected once idle",
    "live_ev_session_idle_close": "Idle cloud session closed by the server: next turn reconnects",
    "live_ev_session_language_refused": (
        "The cloud refused the transcription language: connected without it"
    ),
    "live_ev_audio_transcript_timeout": "No transcript from the cloud within {timeout_s} s",
    "live_ev_facing_cpu_high": (
        "Facing check skipped: CPU at {cpu_percent}% (limit {cpu_max_percent}%)"
    ),
    "live_ev_alone_start": "Nobody seen or heard for a while: stopped looking around",
    "live_ev_alone_face": "Saw a face: looking around again",
    "live_ev_alone_sound": "Heard a sound: looking around again",
    "live_ev_nap_start": "Nobody seen or heard for a while: taking a nap",
    "live_ev_nap_face": "Saw a face: woke from the nap",
    "live_ev_nap_speech": "Heard speech: woke from the nap",
    "live_ev_nap_light": "The light came on: woke from the nap",
    "live_ev_nap_motion": "Saw something move: woke from the nap",
    "live_ev_nap_loud": "Heard a loud sound: woke from the nap",
    "live_ev_media_fist_stop": "A fist held up for {held_s} s: stopped the radio",
    "live_ev_media_voice_stop": "Told to stop the music, name not heard: stopped the radio",
    "live_ev_media_face_wake": (
        "A voice from a face looking at the robot over the radio: sent, the server's words decide"
    ),
    "live_ev_turn_ok": "Answered ({voice})",
    "live_voice_realtime": "cloud voice",
    "live_voice_local": "local voice",
    "live_ev_turn_skip_refused": "Skip refused: a skill already acted in this turn",
    "live_ev_turn_tone_invalid": "Tone of voice ignored: not one of the listed tones",
    "live_ev_turn_not_heard": "Not answered: what you said did not come back",
    "live_ev_turn_offline": "Not answered: offline",
    "live_ev_turn_no_voice": "Not answered: no voice could say it",
    "live_ev_turn_no_route": "Not answered: no route could answer",
    "live_ev_turn_error": "The turn failed",
    "live_ev_turn_no_text": "The answer had no words",
    "live_ev_turn_realtime_lost": "Cloud session lost during the answer",
    "live_ev_turn_interrupted": "Answer cut off",
    "live_ev_turn_skipped": "Skipped by the cloud model",
    "live_ev_turn_stopped": "Stopped on request",
    "live_ev_turn_confirmed": "Preference saved",
    "live_ev_turn_declined": "Preference not saved",
    "live_ev_turn_capped": "Answered, tool rounds capped",
    "live_ev_reply_retry": "Reply lost: trying again ({attempt} of {limit})",
    "live_ev_reply_recovered": "Reply recovered",
    "live_ev_reply_gave_up": "Reply lost: apologizing",
    "live_ev_reply_backup": "Reply lost: the backup chat answered",
    "live_ev_surroundings_described": "Room picture described",
    "live_ev_surroundings_cut": "An image route's reply ran out of tokens, the next was tried",
    "live_ev_surroundings_views_missing": "No room picture, a view had no still frame",
    "live_ev_surroundings_unsupported": "An image route refused the picture (400 or 415)",
    "live_ev_surroundings_failed": "Room picture description failed",
    "live_ev_surroundings_paused": "Room pictures paused after repeated failures",
    "live_ev_surroundings_offline": "No room picture, offline",
    "live_ev_surroundings_asleep": "No room picture, the robot sleeps or rests",
    "live_ev_surroundings_music": "No room picture, the radio plays",
    "live_ev_surroundings_busy": "No room picture, busy",
    "live_ev_surroundings_interval": "No room picture, the last one is too recent",
    "live_ev_surroundings_route_unavailable": "No room picture, image route unavailable",
    "live_ev_surroundings_no_vision": "No room picture, no camera or image encoder",
    "live_ev_surroundings_daily_limit": (
        "No room picture: today's limit is reached or every image route refused today"
    ),
    "route_images": "Sees images (describes camera snapshots as text)",
    "route_images_title": "Sees images: {name}",
    "route_images_on": "Turn on",
    "route_images_off": "Turn off",
    "route_images_on_message": (
        "Room pictures will leave the robot and go to {name}: now and then the robot looks "
        "around and sends a few camera views of the room joined as one picture. Detected faces "
        "are covered; a face the camera misses is not. Check the provider's terms: some bar "
        "users under 18. Only text comes back."
    ),
    "route_images_off_message": "{name} stops receiving camera snapshots.",
    "route_images_state_on": "Snapshots are on",
    "route_images_state_skipped": "Skipped until tomorrow: it answered 429, 400 or 415 today",
    "route_images_state_paused": "Snapshots paused after repeated failures",
    "route_images_state_no_vision": "No camera or image encoder on this robot",
    "route_images_state_offline": "Offline: no snapshot can leave now",
    "route_images_state_daily_limit": "Today's snapshot limit is reached; they resume tomorrow",
    "route_images_state_route_unavailable": "Route unavailable (key, budget or reachability)",
    "route_images_rank": (
        "Priority {n} of {total}: room pictures go to the first route by priority that is "
        "usable and has not refused today"
    ),
    "route_images_up": "Move up",
    "route_images_down": "Move down",
    "route_images_order_title": "Image route priority: {name}",
    "route_images_order_message": (
        "{name} moves to priority {n} of {total}. Only the order changes: the routes, their "
        "endpoints and models stay as they are."
    ),
    "route_images_order_confirm": "Move",
    "route_images_moved": "{name} is now priority {n} of {total}.",
    "live_surroundings": "Surroundings",
    "live_surr_state_on": "Snapshots on",
    "live_surr_state_off": "Snapshots off",
    "live_surr_state_paused": "Paused",
    "live_surr_state_no_vision": "No camera",
    "live_surr_state_offline": "Offline",
    "live_surr_state_route_unavailable": "Route unavailable",
    "live_surr_state_daily_limit": "Today's cap reached or every image route refused today",
    "live_surr_routes": "Image routes",
    "live_surr_route_ready": "ready",
    "live_surr_route_skipped": "skipped until tomorrow ({code})",
    "live_surr_route_paused": "paused for {n} s",
    "live_surr_via": "via {route}",
    "live_surr_paused": "Paused for {n} s after repeated failures.",
    "live_surr_last": "Last sent",
    "live_surr_last_value": "{views}, {n} s ago, {kb} KB, sharpness {score}",
    "live_surr_views": "{views} views over {span}°",
    "live_surr_none": "Nothing sent yet.",
    "live_surr_room": "Room",
    "live_surr_image_alt": "The last room picture sent, views left to right",
    "live_surr_outcome": "Outcome",
    "live_surr_outcome_describing": "waiting for the description",
    "live_surr_outcome_described": "described",
    "live_surr_outcome_failed": "failed",
    "live_surr_outcome_unsupported": "the route refused the picture (HTTP 400 or 415)",
    "live_surr_outcome_daily_limit": (
        "today's limit: the daily cap is reached or the route answered 429"
    ),
    "live_surr_outcome_offline": "offline",
    "live_surr_outcome_route_unavailable": "route unavailable",
    "live_surr_detail_timeout": "timed out",
    "live_surr_detail_empty": "empty reply",
    "live_surr_detail_cut": "empty reply: the token cap ran out",
    "live_surr_cut": "cut by the token cap: {routes}",
    "live_surr_detail_error": "error",
    "live_surr_history": "Last {n} room pictures",
    "live_surr_ago": "{n} s ago",
    "live_surr_loading": "Loading the picture…",
    "live_ev_expression_spoken": "Reacted in its own words: {situation}",
    "live_ev_expression_gesture_only_music": "Music playing: a gesture only ({situation})",
    "live_ev_expression_dropped_stale": "Reaction dropped, too late: {situation}",
    "live_ev_expression_dropped_busy": "Reaction dropped, the talk went on: {situation}",
    "live_ev_expression_dropped_asleep": "Reaction dropped, the robot rests: {situation}",
    "live_ev_expression_dropped_cooldown": "Reaction skipped, said recently: {situation}",
    "live_ev_expression_dropped_replaced": "Reaction replaced by a newer one: {situation}",
    "live_ev_expression_offline_line": "Offline: said the fixed line ({situation})",
    "live_ev_expression_cue": "Offline: a cue instead of words ({situation})",
    "live_ev_expression_offline_silent": "Offline: no reaction ({situation})",
    "live_ev_expression_dropped_session": "No greeting, a talk is open: {situation}",
    "live_route": "Route",
    "live_route_pending": "connecting",
    "live_elapsed": "Waiting for {n} s",
    "live_attention": "In view",
    "live_people": "People: {n}",
    "live_nobody": "Nobody in view.",
    "live_unknown": "Unknown",
    "live_gaze": "gaze target",
    "live_more": "and {n} more",
    "live_more_one": "and one more",
    "live_reflexes": "Reflexes",
    "live_reflex_last": "Last: {name}, {n} s ago",
    "live_reflex_none": "None fired yet.",
    "live_motion": "Motion",
    "live_imu": "IMU",
    "live_imu_off": "This robot has no IMU.",
    "live_imu_tilted": "tilted",
    "live_imu_level": "level",
    "live_imu_picked_up": "picked up",
    "live_imu_on_base": "on its base",
    "live_imu_errors": "Read errors",
    "live_beat": "Beat",
    "live_tempo": "Tempo",
    "live_bpm": "{n} BPM",
    "live_music": "Music",
    "live_music_confidence": "Confidence",
    "live_dance": "Dance",
    "live_dance_state_active": "active",
    "live_dance_state_idle": "idle",
    "live_dance_source": "Source",
    "live_dance_source_room": "music in the room",
    "live_dance_source_own": "own sound",
    "live_dance_source_free": "music with no readable beat",
    "live_dance_bob": "Up and down",
    "live_dance_sway": "Sway",
    "live_dance_accent": "Accent",
    "live_dance_accent_ago": "{n} s ago",
    "live_dance_accent_ago_min": "{n} min ago",
    "live_dance_accent_ago_h": "{n} h ago",
    "live_motion_writing": "Writing poses",
    "live_motion_external": "External control",
    "live_motion_motors_off": "Motors off",
    "live_motion_held": "Holding: target out of reach",
    "live_system": "System",
    "live_cpu_temp": "CPU temperature: {n} °C",
    "live_cpu_temp_none": "CPU temperature: not available",
    "live_cpu_load": "CPU load: {n} %",
    "live_cpu_freq": "CPU clock: {n} MHz",
    "live_cpu_freq_max": "CPU clock: {n} of {max} MHz",
    "live_memory": "Memory used: {n} %",
    "live_swap": "Swap used: {n} %",
    "live_disk": "Disk: {free} GB free ({n} % used)",
    "live_wifi": "Wi-Fi: {n} dBm, link quality {q}",
    "live_process_cpu": "RoboEmot CPU: {n} %",
    "live_process_mem": "RoboEmot memory: {mb} MB, {n} threads",
    "live_process_mem_one": "RoboEmot memory: {mb} MB, {n} thread",
    "live_throttle": "Throttling",
    "live_throttle_ok": "None",
    "live_throttle_active": "Now: {names}",
    "live_throttle_past": "Since boot: {names}",
    "live_throttle_flag_under_voltage": "under-voltage",
    "live_throttle_flag_arm_frequency_capped": "frequency capped",
    "live_throttle_flag_throttled": "throttled",
    "live_throttle_flag_soft_temperature_limit": "soft temperature limit",
    "live_levels": "Audio levels",
    "live_levels_note": "Levels only: no sound leaves the robot and none is kept.",
    "live_mic": "Microphone",
    "live_out": "Robot output",
    "live_db": "{n} dBFS",
    "live_floor": "Noise floor: {n} dBFS",
    "live_level_paused": "paused, motors off",
    "live_level_no_data": "no signal",
    "live_level_unavailable": "not available",
    "live_transcript": "Conversation",
    "live_transcript_note": (
        "Kept in the robot's memory only, never saved. Names appear as the conversation has them."
    ),
    "live_transcript_off": (
        "The transcript is off, so nothing is kept. To turn it on, open Settings, find "
        "webui.live.transcript and switch it on. It applies at once; switching it off "
        "forgets what was kept."
    ),
    "live_transcript_empty": "Nothing said yet.",
    "live_transcript_user": "Heard",
    "live_transcript_user_robot": "Heard (robot)",
    "live_transcript_user_cloud": "Heard (cloud)",
    "live_transcript_robot": "Said",
    "live_transcript_event": "Event",
    "live_transcript_cut": "cut off",
    "live_transcript_clear": "Clear",
    "live_prompts": "LLM prompts",
    "live_prompts_note": (
        "The conversation's chat requests to a cloud LLM and its realtime session's frames, as "
        "sent: names aliased, audio summarized, never a key or an address. Route checks and "
        "voice previews are not listed. Kept in the robot's memory only, never saved."
    ),
    "live_prompts_off": (
        "The LLM prompts log is off, so nothing is kept. To turn it on, open Settings, find "
        "webui.live.prompts and switch it on. It applies at once; switching it off forgets "
        "what was kept."
    ),
    "live_prompts_empty": "No request sent yet.",
    "live_prompts_clear": "Clear",
    "err_live_disabled": "The Live tab is off.",
    "err_live_unavailable": "The Live tab is not available on this robot.",
    "live_video": "Camera",
    "live_video_alt": "Live camera picture",
    "live_video_pause": "Pause",
    "live_video_resume": "Resume",
    "live_video_paused": "Paused.",
    "live_video_note": (
        "A still picture refreshed a few times a second, with face boxes and the names of "
        "people the robot knows. Shown only on this page, never saved. The robot does not "
        "wake or move for it."
    ),
    "live_video_off": (
        "The camera preview is off. To turn it on, open Settings, find webui.live.video and "
        "switch it on. It applies at once. While anyone watches it, every open page shows a "
        "banner."
    ),
    "live_video_banner": "Live video view active",
    "joint_fault": (
        "{name} is not responding. Turn the robot off, free {part}, then turn the robot on."
    ),
    "joint_fault_part": "the joint",
    "err_video_off": "The camera preview is off.",
    "err_video_asleep": "The robot is asleep, so the camera is off.",
    "err_video_no_vision": "Vision is not running on this robot, so there is no picture.",
    "err_video_no_frame": "Waiting for the next camera picture.",
    "err_video_stale": "The camera has not sent a new picture for a while.",
    "err_cross_site": "The camera picture is only served to this page.",
    "live_video_idle": (
        "The preview stopped after a while without activity on this page. Press Resume."
    ),
    "tab_routes": "Routes",
    "tab_settings": "Settings",
    "settings_intro": (
        "Every configuration field, with its current value and the layer that decides it. Each "
        "change asks for the operator PIN and applies at once. A change that loosens a safety "
        "rule is saved to the app configuration file instead and survives a restart."
    ),
    "settings_core": "Core",
    "settings_purpose_safety": "Safety",
    "settings_purpose_voice": "Voice and conversation",
    "settings_purpose_behaviour": "Behaviour and emotions",
    "settings_purpose_perception": "Perception",
    "settings_purpose_motion": "Motion",
    "settings_purpose_models": "Models and privacy",
    "settings_purpose_system": "System",
    "settings_purpose_other": "Other",
    "settings_advanced": "Advanced",
    "settings_robot": "Robot",
    "settings_nav": "Setting groups",
    "settings_search": "Search",
    "settings_search_hint": "By path or description.",
    "settings_changed_only": "Changed only",
    "settings_matches": "{n} settings shown",
    "settings_matches_one": "{n} setting shown",
    "settings_source_runtime": "Runtime",
    "settings_source_derived": "Derived",
    "settings_source_app": "App file",
    "settings_source_preset": "Preset",
    "settings_source_manifest": "Robot manifest",
    "settings_source_defaults": "Defaults",
    "settings_source_schema": "Built-in",
    "settings_source_config": "Configuration",
    "settings_restart": "Restart RoboEmot",
    "settings_restart_hint": 'Settings marked "Restart needed" apply after RoboEmot restarts.',
    "settings_restart_pending": "Saved changes are waiting for a restart.",
    "settings_restart_title": "Restart RoboEmot?",
    "settings_restart_message": (
        "RoboEmot stops and starts again. This page is unavailable for a moment and you will "
        "have to sign in again. What happens:"
    ),
    "settings_restart_confirm": "Restart",
    "settings_restart_started": (
        "Restarting. Wait a few seconds, then reload the page and sign in again."
    ),
    "settings_restart_effect_zero_pose": (
        "The robot goes to its zero pose once the app has stopped."
    ),
    "settings_restart_effect_remote_session_drop": "A remote video or audio session may drop.",
    "settings_restart_effect_kill_on_timeout": (
        "If RoboEmot has not stopped after {timeout_s} s, it is killed."
    ),
    "err_restart_unavailable": "RoboEmot cannot be restarted from here right now.",
    "settings_restart_badge": "Restart needed",
    "settings_restart_goto": "Go to Restart RoboEmot",
    "settings_restart_needed": "Restart RoboEmot for it to take effect.",
    "settings_not_measured": "not measured",
    "settings_show_all": "Show all {n}",
    "settings_private": "Private",
    "settings_secret": "Secret",
    "settings_readonly": "Read-only",
    "settings_json_readonly": "Structured value: edit it in the configuration file.",
    "settings_null": "No value (null)",
    "settings_null_only": "Only without a value (null)",
    "settings_choice_none": "(none)",
    "settings_choice_invalid": "{value} (not valid)",
    "settings_choice_invalid_hint": (
        "The saved value is not one of the current choices: pick one to replace it."
    ),
    "settings_route_move_message": (
        "If this route has an API key, saving sends that key to {host}. Enter the PIN to allow it."
    ),
    "settings_write_only_hint": (
        "The current address holds credentials and is not shown. Type a whole new address to "
        "replace it; it may not hold credentials."
    ),
    "settings_slider": "{path} slider",
    "settings_range_between": "Allowed: {min} to {max}.",
    "settings_range_min": "Allowed: {min} or more.",
    "settings_range_above": "Allowed: more than {min}.",
    "settings_range_above_max": "Allowed: more than {min}, up to {max}.",
    "settings_range_max": "Allowed: {max} or less.",
    "settings_unit": "Unit: {unit}.",
    "settings_range_error": "The value is outside the allowed range. {range}",
    "settings_tuple_item": "Value {n} of {total}",
    "settings_new_item": "New entry",
    "settings_remove_n": "Remove row {n}",
    "settings_dict_key": "Key",
    "settings_dict_value": "Value",
    "settings_add_entry": "Add entry",
    "settings_entry_name": "Name",
    "settings_remove_entry": "Remove entry",
    "settings_no_entries": "No entries.",
    "settings_reveal_message": (
        "Show the private settings (privacy, location). They stay in this page until you "
        "log out or reload."
    ),
    "settings_reset_layer": "Reset to lower layer",
    "settings_reset_done": "Reset.",
    "settings_entry_added": "Entry added.",
    "settings_entry_removed": "Entry removed.",
    "settings_layer_runtime": "Applied now.",
    "settings_layer_app": (
        "Saved permanently in the app configuration file: a safety setting was loosened, and it "
        "survives a restart."
    ),
    "err_key_duplicate": "Two rows use the same key.",
    "settings_default": "Default",
    "settings_save": "Save",
    "voice_switch": "Voice provider",
    "voice_switch_hint": (
        "One choice sets every voice setting together. Custom: the voice settings match no "
        "choice; picking one replaces them."
    ),
    "voice_choice_local": "Local voice (Piper and Vosk, on the robot)",
    "voice_choice_platform": "{label} (route {route})",
    "voice_choice_direct": "Route {route} (direct)",
    "voice_choice_custom": "Custom",
    "voice_choice_unavailable": "{choice}: {reason}",
    "voice_reason_secret_missing": "needs the secret {secret}",
    "voice_reason_models_missing": "the Piper and Vosk models are not installed",
    "voice_reason_piper_missing": "Piper is not installed (reinstall with --piper)",
    "voice_switch_pin_title": "Switch the voice to {choice}",
    "voice_switch_pin_message": (
        "Enter the PIN to see what changes. Nothing is saved until you confirm."
    ),
    "voice_switch_show": "Show changes",
    "voice_switch_diff": "These settings change together, in one save:",
    "voice_switch_line": "{path}: {old} → {new}",
    "voice_switch_opt_in": (
        "Privacy opt-in (SPEC 12): {paths}. On, microphone audio leaves the robot for the "
        "route's server, a child's voice included."
    ),
    "voice_switch_opt_out": (
        "Privacy opt-in turned off (SPEC 12): {paths}. Microphone audio no longer leaves the "
        "robot for a route's server."
    ),
    "voice_switch_audio_to": "With the opt-in on, the utterances' audio goes to {provider}.",
    "voice_switch_unaddressed": (
        "The same consent lets the robot stream every speech segment it hears while it is awake, "
        "not only speech meant for it (a television, people talking to each other), once server "
        "turns are switched on."
    ),
    "voice_switch_confirm": "Switch",
    "voice_switch_same": "The voice already uses this choice.",
    "voice_switch_unrevealed": (
        "The privacy opt-ins are private: this choice ignores them until you use Show with PIN."
    ),
    "settings_edited": "Edited",
    "settings_add": "Add entry",
    "settings_remove": "Remove",
    "settings_admin": "Admin",
    "settings_reveal": "Show with PIN",
    "settings_hidden": "Hidden: privacy and location settings need the PIN to be shown.",
    "settings_admin_hint": "Safety-relevant. The operator PIN doubles as the admin PIN.",
    "settings_pin_title": "Confirm the change",
    "settings_not_persisted": "It is live but was not saved to disk: it ends at the next restart.",
    "settings_not_applied": (
        "Saved, but a part of the robot did not take the new value: restart the app to apply it."
    ),
    "settings_unchanged": "Nothing changed.",
    "settings_none": "No setting can be changed from the web UI.",
    "err_routes_unavailable": "Routes are not available.",
    "err_route_unknown": "No such route.",
    "err_route_busy": "Another check is running. Try again in a moment.",
    "err_preview_rate": (
        "A voice sample of this route was asked for a moment ago. Wait a few seconds."
    ),
    "err_route_budget": "The daily token budget of the route is spent.",
    "err_route_kind": "This kind of route cannot be checked.",
    "err_route_secret": "The route key is not available. Set it on the robot: roboemot secrets set",
    "route_error_secret": "The key of the route is not available.",
    "route_secret_set": "key {name}: set",
    "route_secret_missing": "key {name}: not set",
    "route_error_timeout": "The check took too long and was stopped.",
    "route_error_budget": "The daily token budget ran out during the check.",
    "route_error_failed": "The check could not be completed.",
    "route_error_provider": "No realtime session provider for this robot (platform mode).",
    "route_error_no_extra": "The realtime extra (websockets) is not installed.",
    "route_running": "Check running...",
    "routes_intro": (
        "Conformance check of each LLM route: streaming, tool call, first-token latency and "
        "Italian. It is advisory: it does not enable or block a route, and it uses tokens from "
        "the daily budget of the route."
    ),
    "routes_none": "No LLM route is configured.",
    "route_add_title": "Add a route",
    "route_add_intro": (
        "A route is an OpenAI-compatible model the robot can talk to. Pick its key from the "
        "stored keys below; a key is never typed here. Changes ask for the operator PIN and apply "
        "at once."
    ),
    "route_name": "Name",
    "route_url": "Base URL",
    "route_url_keep": "Leave empty to keep it",
    "route_url_placeholder": "https://api.example.com/v1",
    "route_url_hint_edit": "The stored address is not shown if it holds credentials.",
    "route_model": "Model",
    "route_locality": "Where the model runs",
    "route_locality_auto": "Automatic",
    "route_locality_local": "Local (home network)",
    "route_locality_cloud": "Cloud",
    "route_locality_hint": (
        "A route on this machine or the home network sees real names. Setting one up needs the "
        "configuration file; from here only cloud routes are accepted."
    ),
    "route_kind": "Kind",
    "route_kind_chat": "Chat (text)",
    "route_kind_realtime": "Realtime speech",
    "route_kind_hint": (
        "A realtime speech route streams audio over a WebSocket at its address + /realtime; "
        "conversations do not use it as a chat model. Changing it later on a route with a key "
        "needs the configuration file."
    ),
    "route_protocol": "Realtime protocol",
    "route_protocol_openai_realtime": "OpenAI realtime",
    "route_protocol_gemini_live": "Gemini Live",
    "route_protocol_hint": (
        "Only for a realtime speech route. Gemini Live connects to the address as written "
        "(wss://) and needs direct mode and robot turns. Changing it later means changing the "
        "address with it, so it needs the configuration file."
    ),
    "route_presets": "Start from a preset",
    "route_presets_hint": (
        "A preset fills in the form below. Its key is stored in the API keys card under the name "
        "it shows. After the add, pick the voice on the route's own card, where it can be played."
    ),
    "route_preset_key_missing": (
        "Store the key {name} first in the API keys card below, under that name. This form keeps "
        "the preset."
    ),
    "route_timeout_invalid": "The connect timeout is not a number. Correct it or leave it empty.",
    "route_timeout": "Connect timeout (s)",
    "route_timeout_hint": (
        "Only for a realtime speech route: how long its session may take to connect. Empty uses "
        "the shared realtime setting."
    ),
    "route_voice": "Voice",
    "route_voice_hint": (
        "Only for a realtime speech route: the server's voice name. Pick a known voice or type "
        "any other name. Empty uses the shared realtime voice setting."
    ),
    "voice_preview_play": "Play voice",
    "voice_preview_busy": "Asking the server to say the sample sentence…",
    "voice_preview_played": "Playing {voice}. Save the route to keep this voice.",
    "voice_preview_default": "the default voice",
    "voice_preview_failed": "No sample: the preview failed ({code}).",
    "voice_preview_err_1008": (
        "No sample: the server refused the session (1008). A free key may allow only one "
        "session at a time; try again in a moment."
    ),
    "voice_preview_err_timeout": "No sample: the server took too long. Try again.",
    "voice_preview_err_connect_timeout": "No sample: the connection took too long. Try again.",
    "voice_preview_err_no_audio": "No sample: the server sent no audio.",
    "voice_preview_err_audio_cap": "No sample: the reply was longer than the preview allows.",
    "voice_preview_err_tool_rounds_exceeded": "No sample: the server kept calling tools.",
    "voice_preview_err_offline": "No sample: the robot is offline.",
    "voice_preview_err_pseudonyms": (
        "No sample: pseudonyms are on, so a cloud route gets nothing."
    ),
    "voice_preview_err_setup_unready": "No sample: the session setup could not be built.",
    "voice_preview_err_provider": "No sample: no session provider for this route.",
    "voice_preview_err_no_extra": "No sample: the realtime extra is not installed.",
    "voice_preview_err_service_too_old": "No sample: the voice service is too old for this robot.",
    "voice_preview_err_certificate_refused": (
        "No sample: the voice service's certificate changed or is not trusted."
    ),
    "voice_preview_err_voice_service": "No sample: a voice service route cannot be played yet.",
    "voice_preview_err_failed": "No sample: the preview failed.",
    "voice_preview_err_decode": "The sample arrived but the browser could not play it.",
    "route_key_hosts": "As a realtime route, it may also go to the hosts under: {hosts}.",
    "route_key": "Key",
    "route_key_none": "No key",
    "route_key_literal": "A key written in the configuration file",
    "route_key_hint": "Only stored keys can be chosen. Add one in the API keys card below.",
    "route_key_message": "The key will be sent to {host}. Enter the PIN to allow it.",
    "route_key_insecure": (
        "This address is not encrypted (http): the key will cross the network in clear."
    ),
    "route_add": "Add route",
    "route_save": "Save route",
    "route_edit": "Edit",
    "route_remove": "Remove",
    "route_remove_title": "Remove route {name}?",
    "route_remove_message": "The route is deleted. Its key stays in the store.",
    "route_added": "Route {name} added.",
    "route_saved": "Route {name} saved.",
    "route_partial": "Already saved: {items}. The rest was not sent.",
    "route_removed": "Route {name} removed.",
    "secrets_title": "API keys",
    "secrets_intro": (
        "API keys are stored on the robot and can only be written here, never read back: the "
        "page shows the name of a key and whether a route uses it, not its value. A route "
        "refers to a key by its name."
    ),
    "secrets_none": "No key is stored yet.",
    "secret_name": "Name",
    "secret_name_hint": (
        "Letters, digits, dot, dash or underscore; it starts with a letter or digit."
    ),
    "secret_value": "Key",
    "secret_value_hint": "Pasted once and cleared on save. The page never shows it again.",
    "secret_save": "Save key",
    "secret_saved": "Key {name} saved.",
    "secret_removed": "Key {name} removed.",
    "secret_remove": "Remove",
    "secret_remove_title": "Remove key {name}?",
    "secret_remove_message": "The key is deleted from the robot. This cannot be undone.",
    "secret_used_by": "used by {routes}",
    "secret_unused": "not used by a route",
    "secret_set": "set",
    "secret_unset": "not set",
    "secret_in_use_hint": "Choose another key or no key on those routes first.",
    "err_secrets_unavailable": "API keys are not available.",
    "err_secret_name_invalid": "The key name is not valid.",
    "err_secret_value_invalid": (
        "The key must be visible ASCII characters without spaces, and not too long."
    ),
    "err_secret_in_use": "A route uses this key. Choose another key on that route first.",
    "err_secret_unknown": "No such key.",
    "err_secret_store": "The key store cannot be used. Check its file permissions on the robot.",
    "err_pseudonyms_unavailable": "The list of names is not available.",
    "refused_title": "Names not replaced by aliases",
    "refused_hint": (
        "Registry names that cannot be replaced by an alias (no letter or digit, a word of an "
        "alias template, a word of the request format, a backslash) reach cloud routes as "
        "typed. Rename them to keep them private. Enter the admin PIN to see the list."
    ),
    "refused_show": "Show names",
    "refused_none": "No name is sent as typed.",
    "refused_off": "Pseudonyms for cloud routes are off.",
    "route_check": "Check",
    "route_checking": "Checking...",
    "route_never": "Not checked yet",
    "route_ok": "All checks passed",
    "route_failed": "Some checks failed",
    "route_at": "Checked {at}",
    "check_streaming": "Streaming",
    "check_tool_round_trip": "Tool call round trip",
    "check_first_token_latency": "First-token latency",
    "check_italian": "Italian output",
    "check_realtime_connect": "Connect and session.updated",
    "check_realtime_first_audio": "First audio of a text turn",
    "check_realtime_item_delete": "Delete of an item the robot named",
    "check_realtime_tools": "Tools of the session",
    "rt_mode": "Mode",
    "rt_allocator_host": "Allocator host",
    "rt_connect_host": "Connect host",
    "rt_header_to_connect_host": "Key to the connect host",
    "rt_platform_id_sent": "Platform identifier sent",
    "rt_update_seen": "session.updated seen",
    "rt_first_audio_ms": "First audio (ms)",
    "rt_item_delete": "Item delete",
    "rt_charged": "Tokens charged",
    "rt_failure": "Failure",
    "rt_server_error_code": "Server error code",
    "rt_server_error_about": "Server error about",
    "rt_protocol": "Protocol",
    "rt_setup_ms": "Setup (ms)",
    "rt_close_code": "Server close code",
    "rt_close_1008": "1008: refused by the server (can be transient: check again)",
    "rt_tools_sent": "Tools in the setup",
    "rt_usage_reported": "Tokens the server reported later",
    "route_session": "Running session",
    "rt_s_state": "State",
    "rt_s_reason": "Reason",
    "rt_s_idle_closes": "Closed by the server while idle",
    "rt_s_go_aways": "Server end-of-session notices (goAway)",
    "rt_s_usage_reports": "Token counts that came later",
    "rt_s_items_delete_emulated": "Item deletes emulated by the client",
    "rt_s_wire_session": "Codec counts, this session",
    "rt_s_wire_total": "Codec counts, all sessions",
    "status_pass": "pass",
    "status_fail": "fail",
    "status_skip": "skipped",
    "enroll_intro": "Ask the person to look at the robot. No images are shown or stored here.",
    "enroll_start": "Start enrollment",
    "enroll_cancel": "Cancel",
    "enroll_complete": "Save enrollment",
    "frames": "Frames collected",
    "state": "State",
    "state_idle": "Idle",
    "state_collecting": "Collecting",
    "state_ready": "Ready for consent",
    "state_completed": "Done",
    "state_cancelled": "Cancelled",
    "state_timed_out": "Timed out",
    "state_completing": "Saving",
    "state_unavailable": "Vision is not running",
    "hint_no_face": "No face in view",
    "hint_too_far": "Move closer",
    "hint_too_close": "Move back a little",
    "hint_too_dark": "Too dark",
    "hint_multiple_faces": "Only one person at a time",
    "hint_look_at_robot": "Look at the robot",
    "hint_hold_still": "Hold still",
    "hint_turn_head": "Turn your head slightly left and right",
    "display_name": "Display name",
    "consent_who": "Name of the person who consents",
    "scope_title": "Consent covers",
    "scope_face": "Face recognition",
    "scope_voice": "Speaker recognition (voice)",
    "scope_refresh": "Adding new samples over time",
    "agree": "The person consenting has read the text above and agrees.",
    "consent_title": "Consent",
    "consent_biometric": (
        "The robot stores face (and, if chosen, voice) embeddings of this person to recognise "
        "them. These are biometric data, a special category under GDPR Art. 9. Camera images "
        "are discarded after enrollment. The person can ask to see or erase their data at any "
        "time."
    ),
    "consent_cloud_names": (
        "Names, preferences and conversation text may be sent to the cloud language-model "
        "provider the robot uses, which processes them as personal data. The robot sends real "
        "names to such routes."
    ),
    "consent_cloud_pseudonyms": (
        "Names, preferences and conversation text may be sent to the cloud language-model "
        "provider the robot uses, which processes them as personal data. On such routes the "
        "robot replaces the names in its registry with neutral aliases. Routes on this "
        "machine or the home network receive real names, so a gateway on the network that "
        "forwards to a cloud provider must be marked as cloud by the administrator. A cloud "
        "speech voice still hears the names it speaks. A nickname, a misspelt name or other "
        "personal details said aloud are not replaced, nor is a registry name the robot cannot "
        "alias (one without letters, a word of the alias template or a structural word such "
        'as "user"): it is sent as written.'
    ),
    "registry_title": "Registry",
    "registry_empty": "Nothing registered yet.",
    "kind_person": "Person",
    "kind_animal": "Animal",
    "kind_object": "Object",
    "status_pending": "pending",
    "status_active": "active",
    "last_seen": "Last seen",
    "never": "never",
    "rename": "Rename",
    "merge": "Merge into...",
    "merge_pick": "Merge into this one",
    "forget": "Forget (erase everything)",
    "delete": "Delete",
    "confirm_forget": "Erase all data of {name}? This cannot be undone.",
    "confirm_delete": "Delete {name}? This cannot be undone.",
    "confirm_purge": "Purge this unreadable item? This cannot be undone.",
    "quarantined_title": "Unreadable items",
    "quarantined_none": "None.",
    "purge": "Purge",
    "new_name": "New name",
    "catalogue_intro": (
        "Import XMP sidecars written by your photo tool. People, pets and objects "
        "become pending records; people stay name-only until they go through "
        "enrollment. A photo is optional, is read in memory and is never stored."
    ),
    "catalogue_xmp": "XMP sidecar (.xmp)",
    "catalogue_photo": "Its photo (JPEG or PNG, optional)",
    "catalogue_import": "Import",
    "catalogue_pending": "To review: pending and automatic records",
    "catalogue_none": "Nothing to review.",
    "catalogue_live": "Seen now",
    "catalogue_live_none": "The robot does not see any animal or object right now.",
    "catalogue_pick": "Pick what the robot sees to confirm a record.",
    "catalogue_confirm": "This is {name}",
    "catalogue_activate": "Activate from photo",
    "catalogue_report": "{created}, {existing}.",
    "catalogue_created": "{n} created",
    "catalogue_created_one": "{n} created",
    "catalogue_known": "{n} already known",
    "catalogue_known_one": "{n} already known",
    "catalogue_conflicts": "Tags to fix",
    "catalogue_truncated": "The sidecar was longer than the limit; the rest was ignored.",
    "catalogue_clear": "Forget collected sightings",
    "catalogue_clear_confirm": (
        "Forget what the robot has collected about animals and objects it does not know yet?"
    ),
    "catalogue_cleared": "Forgotten: {n}.",
    "catalogue_cleared_one": "Forgotten: {n}.",
    "tombstones_clear": "Allow deleted imports to come back ({n})",
    "tombstones_clear_confirm": (
        "A new import will create the pending records you deleted before. Continue?"
    ),
    "tombstones_cleared": "Cleared: {n}.",
    "tombstones_cleared_one": "Cleared: {n}.",
    "catalogue_read_failed": "The file could not be read.",
    "photo_used": "Photo used.",
    "photo_no_embedder": "Photo skipped: object recognition is not running.",
    "photo_dims_mismatch": "Photo skipped: its shape does not match the sidecar.",
    "origin_auto": "automatic",
    "origin_xmp": "from catalogue",
    "origin_enrolled": "enrolled",
    "has_appearance": "has appearance",
    "no_appearance": "no appearance yet",
    "conflict_category_conflict": "two different categories",
    "conflict_unknown_category": "category not recognised",
    "err_xmp_required": "Choose an XMP file.",
    "err_xmp_too_large": "The XMP file is too large.",
    "err_xmp_not_xml": "The file is not valid XMP.",
    "err_xmp_forbidden_xml": "The file uses XML features that are not accepted.",
    "err_image_format": "Only JPEG and PNG photos are accepted.",
    "err_image_corrupt": "The photo could not be read.",
    "err_image_too_large": "The photo is too large.",
    "err_image_too_many_pixels": "The photo has too many pixels.",
    "err_image_unsupported": "Photos cannot be read on this robot.",
    "err_not_pending": "This record is already active.",
    "err_entry_gone": "The robot no longer sees that. Pick it again.",
    "err_no_appearance": "There is no appearance to use yet. Pick something the robot sees.",
    "err_kind_mismatch": "That is not the same kind of thing.",
    "err_category_mismatch": "That is not the same category.",
    "err_catalogue_unavailable": "The catalogue is not available.",
    "err_import_busy": "Another import is running. Try again in a moment.",
    "err_pending_invalid": "That imported name is not available any more.",
    "photo_no_regions": "Photo not used: the sidecar has no animal or object regions.",
    "photo_partial": "Photo partly used: time ran out. Import the same files again to finish.",
    "pending_link": "Link to an imported name",
    "pending_none": "None: this is a new person",
    "debug_title": "Diagnostics report",
    "debug_refresh": "Refresh",
    "saved": "Saved.",
    "err_generic": "Something went wrong.",
    "err_unauthorized": "Please log in.",
    "err_csrf": "Session check failed, reload the page.",
    "err_bad_pin": "Wrong PIN.",
    "err_setting_not_allowed": "This setting cannot be changed from the web UI.",
    "err_setting_guardrail": "The change was refused: it would loosen a safety or privacy rule.",
    "err_setting_invalid": "The value is not valid for this setting.",
    "err_settings_unavailable": "Settings are not available.",
    "err_batch_empty": "There is nothing to save.",
    "err_batch_too_long": "Too many settings in one save.",
    "err_batch_duplicate": "The same setting appears twice in one save.",
    "err_batch_endpoint_move": (
        "Nothing was saved: one change moves a route with an API key to another address. Save "
        "that address on its own."
    ),
    "err_batch_loosens_safety": (
        "Nothing was saved: one change loosens a safety limit. Save that setting on its own."
    ),
    "err_value_type": "The value has the wrong type.",
    "err_value_range": "The value is outside the allowed range.",
    "err_value_choice": "The value is not one of the allowed choices.",
    "err_text_invalid": "The text has characters that are not allowed.",
    "err_persist_failed": "The configuration file could not be written; nothing was changed.",
    "err_value_merged": "Entries can be added or changed here, not removed.",
    "err_text_too_long": "The text is too long.",
    "err_key_invalid": "The name can only use letters, digits, dash and underscore.",
    "err_entry_exists": "An entry with this name already exists.",
    "err_entry_invalid": "The entry has a field that cannot be set from the web UI.",
    "err_entry_in_lower_layer": (
        "This entry comes from the configuration file and cannot be removed here."
    ),
    "err_entry_not_removed": "The entry could not be removed; nothing was changed.",
    "err_endpoint_ack_required": (
        "This route has an API key. Saving sends that key to {host}. Enter the PIN and press "
        "the button again to allow it."
    ),
    "err_url_local_refused": (
        "From this page a route cannot point at this robot or at a link-local address. Write "
        "such a route in the app config."
    ),
    "err_url_query": "The address of a route cannot hold a query (?) or a fragment (#).",
    "err_url_credentials": (
        "The address must not hold a user name, password, token or ${secret:...} reference. "
        "Store the key with `roboemot secrets set NAME` and use ${secret:NAME} as the api_key."
    ),
    "err_language_unsupported": "The voice stack has no speech models for this language.",
    "err_not_resettable": (
        "This field belongs to an entry added here and cannot be reset on its own."
    ),
    "err_list_empty": "The list needs at least one entry.",
    "err_list_too_long": "The list has too many entries.",
    "err_phrase_too_long": "An entry is too long.",
    "err_phrase_invalid": "An entry has characters that are not allowed.",
    "err_locked": (
        "Too many attempts. Try again later, or restart the app or run set-pin on the robot."
    ),
    "err_pin_digits": "The PIN must be digits only.",
    "err_pin_too_short": "The PIN is too short.",
    "err_pin_not_set": "No PIN is set yet.",
    "err_name_required": "A name is required.",
    "err_name_invalid": "The name has characters that are not allowed.",
    "err_name_too_long": "The name is too long.",
    "err_consent_not_agreed": "Consent has to be confirmed.",
    "err_scope_invalid": "Pick at least one consent scope.",
    "err_id_invalid": "Invalid identifier.",
    "err_unknown_field": "Unexpected field.",
    "err_confirm_required": "Confirmation required.",
    "err_not_found": "Not found.",
    "err_wrong_kind": "Not possible for this kind of record.",
    "err_consent_refused": "The registry refused the consent record.",
    "err_enrollment_not_ready": "Enrollment is not ready to be saved.",
    "err_forget_incomplete": "Erasure was incomplete. Try again.",
    "err_not_implemented": "Not available yet.",
    "err_body_too_large": "Request too large.",
    "err_bad_request": "Bad request.",
    "err_origin": "Request origin refused.",
    "err_vector_leak": "Response blocked.",
    "err_unreachable": "Cannot reach the robot.",
    # affect labels of the default config (an owner's own label is shown as written)
    "affect_label_calm": "calm",
    "affect_label_joy": "joy",
    "affect_label_curiosity": "curiosity",
    "affect_label_surprise": "surprise",
    "affect_label_sadness": "sadness",
    "affect_label_fear": "fear",
    "affect_label_annoyance": "annoyance",
    "affect_label_sleepy": "sleepy",
    # reflex rules of the default config
    "live_reflex_name_startle_loud": "startle at a loud sound",
    "live_reflex_name_withdraw_close": "pull back from something too close",
    "live_reflex_name_turn_to_voice": "turn toward a voice",
    "live_reflex_name_startle_lift": "startle when lifted",
    # codes inside the Live events and notes (roboemot.diag), worded
    "live_code_off": "off",
    "live_code_didnt_catch": "did not catch it",
    "live_code_failed_action": "a radio station dropped",
    "live_code_shown_object": "a thing shown",
    "live_code_returning_person": "a person came back",
    "live_code_blocked": "blocked",
    "live_code_connecting": "connecting",
    "live_code_connected": "connected",
    "live_code_closed": "closed",
    "live_code_fallback_local": "using the local voice",
    "live_code_no_route": "no route",
    "live_code_no_opt_in": "audio to the cloud not allowed",
    "live_code_no_extra": "realtime extra not installed",
    "live_code_provider": "no session provider",
    "live_code_pseudonyms": "names cannot be aliased for this host",
    "live_code_budget": "token budget spent",
    "live_code_unavailable": "unavailable",
    "live_code_conversation_end": "conversation ended",
    "live_code_asleep": "the robot is asleep",
    "live_code_shutdown": "shutting down",
    "live_code_reconfigured": "settings changed",
    "live_code_expired": "expired",
    "live_code_input_reset": "audio input reset",
    "live_code_pending_calls": "a tool call left open",
    "live_code_closed_by_server": "closed by the server",
    "live_code_go_away": "the server ended the session",
    "live_code_idle_close": "idle, closed by the server",
    "live_code_server_refused": "refused by the server again (key, quota or access)",
    "live_code_setup_unready": "the session setup was not ready",
    "live_code_connect_failed": "connection failed",
    "live_code_connect_timeout": "connection timed out",
    "live_code_connection_lost": "connection lost",
    "live_code_key_unavailable": "key unavailable",
    "live_code_oversize": "message too large",
    "live_code_receive_failed": "receive failed",
    "live_code_send_failed": "send failed",
    "live_code_send_stuck": "send stuck",
    "live_code_stall": "the answer stalled",
    "live_code_service_too_old": "the voice service is too old for this robot",
    "live_code_character": (
        "the robot's safety rules are too long for the voice service (or its persona is "
        "empty): nothing was sent"
    ),
    "live_code_character_changed": "the robot's character changed",
    "live_code_certificate_refused": (
        "the voice service's certificate changed or is not trusted: nothing was sent"
    ),
    "live_code_no_session": "no session",
    "live_code_timeout": "timed out",
    "live_code_connection": "connection error",
    "live_code_os_error": "system error",
    "live_code_runtime_error": "runtime error",
    "live_code_value_error": "invalid value",
    "live_code_key_error": "missing key",
    "live_code_type_error": "wrong type",
    "live_code_cancelled": "cancelled",
    "live_code_vad": "voice detector",
    "live_code_onset": "sound onset",
    "live_code_keyword": "keyword",
    "live_code_quiet": "silence",
    "live_code_speech_end": "end of speech",
    "live_code_refused": "refused",
    "live_code_url_key_host": "key not sent to this host",
    "live_code_other": "other",
    # route check reasons (llm.conformance, realtime.check)
    "check_reason_chunks": "chunks: {chunks}",
    "check_reason_chunks_cut": "chunks: {chunks}, cut at max_tokens {max_tokens}",
    "check_reason_no_stream": "no streamed text",
    "check_reason_stream_broke": "stream broke; chunks received: {chunks}",
    "check_reason_no_text_stream": "no text in the stream",
    "check_reason_single_chunk": "text came as a single chunk",
    "check_reason_out_of_tokens": "ran out of tokens before answering (max_tokens {max_tokens})",
    "check_reason_no_content_within": "no content within {limit} s",
    "check_reason_no_answer": "no answer to measure",
    "check_reason_latency": (
        "{seconds} s of {limit} s allowed (one cold sample, TLS setup included)"
    ),
    "check_reason_no_reply": "no reply to judge",
    "check_reason_too_short": "reply too short to judge (words: {count})",
    "check_reason_italian_ratio": "{ratio}% Italian stopwords, {need}% needed",
    "check_reason_unreachable": "route unreachable",
    "check_reason_budget_spent": "daily token budget spent by the earlier request",
    "check_reason_tool_failed": "tool request failed",
    "check_reason_no_tool_call": "no tool call in the reply",
    "check_reason_unknown_tool": "tool call names an unknown tool",
    "check_reason_bad_arguments": "tool call arguments are not a JSON object within limits",
    "check_reason_no_call_id": "tool call has no id",
    "check_reason_budget_before_answer": "daily token budget spent before the answer",
    "check_reason_tool_result_rejected": "tool result rejected",
    "check_reason_no_text_after": "no text answer after the tool result",
    "check_reason_round_trip_ok": "call, result and answer",
    "check_reason_connected": "session ready",
    "check_reason_session_failed": "session failed: {failure}",
    "check_reason_first_audio": "{ms} ms",
    "check_reason_no_audio": "no audio",
    "check_reason_item_create_refused": "item create refused",
    "check_reason_item_delete_accepted": "accepted",
    "check_reason_item_delete_refused": "refused",
    "check_reason_item_delete_unconfirmed": "not confirmed",
    "check_reason_item_delete_emulated": "emulated by the client: the server has no item delete",
    "check_reason_no_tools": "no tool: the robot could not skip or act",
    "check_reason_tool_rounds_exceeded": "tool calls still open after {rounds} rounds",
    "check_why_http": "{detail}",
    "check_why_timeout": "timed out",
    "check_why_unreachable": "route unreachable",
    "check_why_error": "error {detail}",
    "check_withheld": "server message withheld: it quoted the request",
    "check_reasoned": "the model reasoned for {n} chars before answering",
    "check_reasoned_one": "the model reasoned for {n} char before answering",
    "rt_mode_direct": "direct",
    "rt_mode_platform": "platform",
    "rt_header_sent": "sent",
    "rt_header_refused": "refused",
    "rt_header_not_sent": "not sent",
    "rt_header_none": "the route has no key",
    "rt_item_not_run": "not run",
    "rt_item_accepted": "accepted",
    "rt_item_refused": "refused",
    "rt_item_unconfirmed": "not confirmed",
    "rt_item_emulated": "emulated (no server confirmation)",
    # vision categories (registry.xmp.CATEGORIES)
    "category_bird": "bird",
    "category_cat": "cat",
    "category_dog": "dog",
    "category_horse": "horse",
    "category_sheep": "sheep",
    "category_cow": "cow",
    "category_cup": "cup",
    "category_bottle": "bottle",
    "category_chair": "chair",
    "category_couch": "couch",
    "category_tv": "TV",
    "category_laptop": "laptop",
    "category_book": "book",
    "category_remote": "remote control",
    "category_bowl": "bowl",
    "category_potted_plant": "potted plant",
    "category_cell_phone": "mobile phone",
    "category_teddy_bear": "teddy bear",
    # the Emotions tab (SPEC 11A, 12)
    "tab_emotions": "Emotions",
    "emo_intro": (
        "How the robot feels right now and why, with two tests. This tab updates while it is "
        "open and in view; it shows no person, picture or sound."
    ),
    "emo_disabled_title": "The Emotions tab is off",
    "emo_disabled_body": (
        "To turn it on, open Settings, find webui.emotions.enabled and switch it on. It applies "
        "at once, with no restart."
    ),
    "emo_affect": "Affect",
    "emo_baseline": "Resting point: valence {v}, arousal {a}",
    "emo_register": "Register",
    "emo_register_intro": "How the robot behaves with the people in view, after the persona.",
    "emo_register_none": "No register yet.",
    "emo_people": "People it covers",
    "emo_persona": "Persona",
    "emo_persona_intro": "What the personality changes in movement and voice.",
    "emo_circadian": "Daily rhythm",
    "emo_sleepiness": "Sleepiness",
    "emo_circ_amplitude": "Movement scale",
    "emo_expression": "Last expression",
    "emo_expression_none": "No expression played yet.",
    "emo_expression_line": "{label}, amplitude {amp}; {n} played since the start",
    "emo_expression_line_one": "{label}, amplitude {amp}; {n} played since the start",
    "emo_moved": "What moved the affect",
    "emo_moved_none": "Nothing moved it yet.",
    "emo_moved_note": "Newest first, kept in memory while this tab is on. Events are config names.",
    "emo_ago": "{n} s ago",
    "emo_rule": "rule #{n}",
    "emo_llm": "the conversation",
    "emo_no_label": "no label",
    "emo_delta": "valence {dv}, arousal {da}",
    "emo_controls": "Try it",
    "emo_controls_intro": (
        "Each test asks for the PIN. The robot moves as it would on its own: the same register, "
        "persona, daily rhythm and safety limits."
    ),
    "emo_play": "Play",
    "emo_play_label": "Expression or gesture",
    "emo_play_hint": "It plays at the next behaviour tick, as when the conversation asks for it.",
    "emo_group_labels": "Expressions",
    "emo_group_gestures": "Gestures",
    "emo_play_message": "Play {name} on the robot? It moves within its safety limits.",
    "emo_play_queued": "{name} will play in a moment.",
    "emo_play_not_queued": (
        "{name} was not played: too soon after the last one, or the robot is resting."
    ),
    "emo_inject": "Fire the rule",
    "emo_inject_label": "Appraisal rule",
    "emo_inject_hint": (
        "Acts as if the rule's event happened. Its cooldown starts, so the real event is ignored "
        "for a while after."
    ),
    "emo_rule_option": "#{n} {event} → {label}",
    "emo_inject_message": "Fire rule #{n} as if its event happened?",
    "emo_inject_fired": "Rule #{n} fired.",
    "emo_inject_cooldown": "Rule #{n} did not fire: it is in its cooldown.",
    "gesture_nod": "nod",
    "gesture_shake": "head shake",
    "gesture_puzzled": "puzzled",
    "gesture_perk_up": "perk up",
    "err_emotions_disabled": "The Emotions tab is off.",
    "err_emotions_unavailable": "The Emotions tab is not available on this robot.",
    "err_robot_asleep": "The robot is asleep: tests are off.",
    "err_motors_off": "The motors are off: tests are off.",
    "err_external_control": "Someone or something is moving the robot: tests are off.",
    "err_unknown_expression": "This robot has no such expression or gesture.",
    "err_unknown_rule": "No such appraisal rule.",
    "tab_tools": "Tools",
    "settings_purpose_tools": "Voice tools",
    "tools_intro": (
        "The robot's voice tools: what is set, what was missed and what plays, with each tool's "
        "switch and settings. Every change asks for the PIN."
    ),
    "tools_name_sleep": "Sleep",
    "tools_name_scheduler": "Timers and reminders",
    "tools_name_weather": "Weather",
    "tools_name_radio": "Radio",
    "tools_about_sleep": "Asked to, the robot takes a nap; its name wakes it.",
    "tools_about_scheduler": (
        "Timers and reminders set by voice; the robot announces them when they are due."
    ),
    "tools_about_weather": (
        "The forecast from Open-Meteo for the place below. On, the place goes to Open-Meteo."
    ),
    "tools_about_radio": (
        "Internet radio from the station list. On, the robot connects to the station's address."
    ),
    "tools_switch_label": "On",
    "tools_switch_title": "{tool}: switch",
    "tools_switch_on": "Turn on",
    "tools_switch_off": "Turn off",
    "tools_opt_in": (
        "Admin opt-in (SPEC 12): {paths}. On, the robot connects to an internet service when asked."
    ),
    "tools_opt_out": (
        "Admin opt-in turned off (SPEC 12): {paths}. The robot no longer connects to that service."
    ),
    "tools_status_ready": "Ready",
    "tools_status_off": "Off",
    "tools_status_unavailable": "Not available",
    "tools_unavailable_sleep": "The circadian rhythm is not running.",
    "tools_unavailable_scheduler": "Timers need the voice listener, which is not running.",
    "tools_unavailable_weather": "Set a place first.",
    "tools_unavailable_radio": "Add a station, or this robot's speaker cannot play music.",
    "tools_settings": "Settings",
    "tools_settings_unavailable": "The settings cannot be read now; only the status is shown.",
    "tools_items": "Timers and reminders",
    "tools_items_none": "No timer or reminder is set.",
    "tools_items_off": "Timers and reminders are off.",
    "tools_items_unavailable": "Timers and reminders are not available on this run.",
    "tools_kind_timer": "Timer",
    "tools_kind_reminder": "Reminder",
    "tools_no_label": "no label",
    "tools_repeat_once": "once",
    "tools_repeat_daily": "every day",
    "tools_repeat_weekdays": "on weekdays",
    "tools_repeat_days": "on {days}",
    "tools_weekday_1": "Monday",
    "tools_weekday_2": "Tuesday",
    "tools_weekday_3": "Wednesday",
    "tools_weekday_4": "Thursday",
    "tools_weekday_5": "Friday",
    "tools_weekday_6": "Saturday",
    "tools_weekday_7": "Sunday",
    "tools_cancel": "Cancel",
    "tools_cancel_message": "Cancel “{what}”? It will not be announced.",
    "tools_cancelled": "Cancelled.",
    "tools_missed": "Missed",
    "tools_missed_intro": "These came due while RoboEmot was not running and were not announced.",
    "tools_missed_none": "Nothing was missed.",
    "tools_missed_clear": "Clear the list",
    "tools_missed_clear_message": "Clear the list of missed timers and reminders?",
    "tools_missed_cleared": "The list of missed items is clear.",
    "tools_playing": "Now playing",
    "tools_playing_none": "Nothing plays.",
    "tools_playing_line": "{name}, music volume {volume} dB",
    "tools_radio_stop": "Stop",
    "tools_radio_stop_message": "Stop the radio?",
    "tools_radio_stopped": "The radio stopped.",
    "tools_radio_test_ok": "{name} plays.",
    "tools_radio_test_unreachable": "{name} could not be reached.",
    "tools_radio_test_disabled": "{name} cannot play now: the robot is asleep.",
    "tools_place_title": "Place",
    "tools_place": "Place: {place}",
    "tools_place_unnamed": "set, without a name",
    "tools_place_none": "No place is set: the weather tool stays off.",
    "tools_place_hidden": "A place is set; its name is private.",
    "tools_place_search_label": "Search for a place",
    "tools_place_search_hint": (
        "The search goes to Open-Meteo's place search; the name you type is not stored."
    ),
    "tools_place_search": "Search",
    "tools_place_search_message": "Search Open-Meteo for this place.",
    "tools_place_results_none": "No place matches.",
    "tools_place_use": "Use",
    "tools_place_use_message": "Set the place to {place} (circadian.location and its name).",
    "tools_stations": "Stations",
    "tools_stations_intro": (
        "The robot plays only these addresses; the model picks a station by name or genre."
    ),
    "tools_stations_none": "No station yet.",
    "tools_station_test": "Test play",
    "tools_station_test_message": "Play {name} now?",
    "tools_station_remove": "Remove",
    "tools_station_remove_message": "Remove the station {name}?",
    "tools_station_removed": "{name} was removed.",
    "tools_station_lower": "This station is in a configuration file; remove it there.",
    "tools_station_new": "New station",
    "tools_station_name": "Name",
    "tools_station_url": "Stream address",
    "tools_station_url_hint": "http or https, no user name, quotes or spaces.",
    "tools_station_genres": "Genres",
    "tools_station_genres_hint": "Separated by commas, for example jazz, news.",
    "tools_station_language": "Language (optional)",
    "tools_station_needs": "A station needs a name and an address.",
    "tools_station_add": "Add",
    "tools_station_add_message": "Add the station {name}.",
    "tools_station_added": "{name} was added.",
    "err_radio_catalogue_unavailable": "The station catalogue cannot be read; see the robot's log.",
    "tools_catalogue": "Station catalogue",
    "tools_catalogue_intro": (
        "Checked streams that ship with RoboEmot, grouped by genre. Nothing plays until you add a "
        "station; an added station is a normal station you can edit or remove."
    ),
    "tools_catalogue_group_jazz": "Jazz",
    "tools_catalogue_group_ambient_chillout": "Ambient, chillout",
    "tools_catalogue_group_funk_soul_rnb": "Funk, soul, R&B",
    "tools_catalogue_group_hiphop_rap": "Hip-hop, rap",
    "tools_catalogue_group_rock": "Rock",
    "tools_catalogue_group_metal_progressive": "Metal, progressive",
    "tools_catalogue_add_all": "Add all",
    "tools_catalogue_add_all_message": "Add {n} stations of {group}.",
    "tools_catalogue_add_all_message_one": "Add {n} station of {group}.",
    "tools_catalogue_added": "Added",
    "tools_catalogue_all_added": "Every station of {group} is already in the list.",
    "tools_catalogue_added_n": "{n} stations added.",
    "tools_catalogue_added_n_one": "{n} station added.",
    "tools_catalogue_skipped_n": "{n} already in the list.",
    "tools_catalogue_failed_n": "{n} could not be added.",
    "tools_catalogue_failed_n_one": "{n} could not be added.",
    "tools_catalogue_stopped": "Stopped: {reason} {n} stations were not tried.",
    "tools_catalogue_stopped_one": "Stopped: {reason} {n} station was not tried.",
    "tools_catalogue_unofficial": (
        "Unofficial stream: the operator publishes no permission for players like this one."
    ),
    "tools_catalogue_policy": "{operator}: streaming terms",
    "err_tools_unavailable": "The Tools tab is not available on this robot.",
    "err_scheduler_unavailable": "Timers and reminders are not available on this run.",
    "err_radio_unavailable": "This robot's speaker cannot play the radio.",
    "err_radio_disabled": "The radio is off: turn it on first.",
    "err_skill_packs_unavailable": "Skills are not available: turn on the robot's voice first.",
    "err_unknown_pack": "That skill is not installed.",
    "err_llm_skills_missing": (
        "Skills need the tools skill_pack_start and skill_pack_end in conversation.llm_skills."
    ),
    "err_max_enabled": "Too many skills are on: turn one off first.",
    "err_too_large_for_route": "This skill is too large for the route {route}.",
    "err_exists": "A skill with this name is already installed: choose Replace.",
    "err_invalid": "The skill file is not valid.",
    "err_bad_upload": "The upload could not be read.",
    "err_too_large": "The upload is too large.",
    "err_too_many_files": "The archive holds too many files.",
    "err_bad_path": "The archive holds a path outside its folder.",
    "err_link": "The archive holds a link, which is not allowed.",
    "err_not_zip": "Upload a SKILL.md file or a .zip archive.",
    "err_no_skill_md": "The upload has no SKILL.md file.",
    "err_bad_zip": "The archive is damaged or uses a format that cannot be read.",
    "skills_reason_reserved_text": (
        'The instructions contain the reserved line "End of the skill pack text."'
    ),
    "skills_title": "Skills",
    "skills_intro": (
        "Skills are text files (SKILL.md) that teach the robot an activity, such as a quiz. A "
        "new skill is off until you turn it on after reading its text. The robot starts one "
        "only when someone asks for it."
    ),
    "skills_none": "No skill is installed. Add a SKILL.md file or a .zip archive.",
    "skills_tools_missing": (
        "The tools skill_pack_start and skill_pack_end are not in conversation.llm_skills, so "
        "no skill can be used."
    ),
    "skills_state_on": "On",
    "skills_state_off": "Off",
    "skills_state_invalid": "Invalid",
    "skills_state_missing": "Missing",
    "skills_state_too_large": "Too large",
    "skills_reason_no_skill_md": "The folder has no SKILL.md file.",
    "skills_reason_not_utf8": "SKILL.md is not UTF-8 text.",
    "skills_reason_no_front_matter": "SKILL.md does not start with a --- block.",
    "skills_reason_bad_name": "The name uses characters other than a-z, 0-9 and hyphens.",
    "skills_reason_name_mismatch": "The name differs from the folder name.",
    "skills_reason_no_description": "The description is missing.",
    "skills_reason_description_too_long": "The description is too long.",
    "skills_reason_body_empty": "The instructions are empty.",
    "skills_reason_body_too_long": "The instructions are too long.",
    "skills_too_large": "Too large for the route {route}: the robot skips it.",
    "skills_ignored": "Not used, because RoboEmot runs no code from skills: {files}",
    "skills_turn_on": "Turn on",
    "skills_turn_off": "Turn off",
    "skills_remove": "Remove",
    "skills_end": "End",
    "skills_active": "Active now: {name}",
    "skills_add": "Add skill",
    "skills_rescan": "Rescan",
    "skills_replace": "Replace",
    "skills_on_message": (
        "Read the text of “{name}”. Once on, the robot follows it when someone asks for this "
        "activity."
    ),
    "skills_on_done": "“{name}” is on.",
    "skills_off_message": "Turn off “{name}”? If it is active now, it ends.",
    "skills_remove_message": "Remove “{name}” from the robot? Its folder is deleted.",
    "skills_end_message": "End the active skill now?",
    "skills_rescan_message": "Read the skill folders again?",
    "skills_add_message": "Add “{file}”? The new skill stays off until you turn it on.",
    "skills_replace_message": (
        "A skill with the name in “{file}” is installed. Replace it? The replaced skill is "
        "turned off."
    ),
    "skills_added": "Skill added. It is off until you turn it on.",
    "err_unknown_item": "That timer or reminder is gone.",
    "err_unknown_station": "No station has that name.",
    "err_geocode_unreachable": "The place search could not be reached.",
    "err_geocode_failed": "The place search gave an answer that cannot be read.",
    "err_query_invalid": "Type a place name; this one is empty or too long.",
    "err_tools_too_soon": "Wait a few seconds before you try again.",
}

IT: dict[str, str] = {
    "no_pin": "Nessun PIN operatore impostato. Impostalo con l'installer o con la CLI.",
    "err_busy": "Sto controllando un altro PIN. Riprova tra un momento.",
    "err_bad_host": "Host non accettato.",
    "dialog_cancel": "Annulla",
    "dialog_confirm": "Conferma",
    "dialog_retry_in": "Riprova tra {n} s.",
    "confirm_merge": "Unire {drop} in {keep}? Non si può annullare.",
    "theme": "Tema",
    "theme_auto": "Auto",
    "theme_light": "Chiaro",
    "theme_dark": "Scuro",
    "theme_high_contrast": "Contrasto",
    "title": "RoboEmot",
    "loading": "Caricamento...",
    "notice_dismiss": "Chiudi",
    "retry": "Riprova",
    "named_action": "{action}: {name}",
    "table_actions": "Azioni",
    "table_kind_status": "Tipo e stato",
    "table_kind_origin": "Tipo e origine",
    "table_secret_status": "Stato",
    "table_secret_used_by": "Usata da",
    "stale_since": "Ultimo aggiornamento alle {at}. Nuovo tentativo in corso.",
    "login_title": "Accesso operatore",
    "pin": "PIN",
    "login": "Accedi",
    "logout": "Esci",
    "tabs_label": "Sezioni",
    "tab_enroll": "Registrazione",
    "tab_registry": "Anagrafica",
    "tab_catalogue": "Catalogo",
    "tab_debug": "Diagnostica",
    "tab_live": "Dal vivo",
    "live_title": "Stato interno",
    "live_intro": (
        "Che cosa sta facendo il robot adesso. La scheda si aggiorna finché è aperta e "
        "visibile; non viene salvato nulla."
    ),
    "live_disabled_title": "La scheda Live è spenta",
    "live_disabled_body": (
        "Mostra chi vede il robot, quindi è spenta di default. Per accenderla apri "
        "Impostazioni, cerca webui.live.enabled e attivala. Vale subito, senza riavvio."
    ),
    "live_mood": "Umore",
    "live_valence": "Valenza",
    "live_arousal": "Attivazione",
    "live_intensity": "Intensità",
    "live_energy": "Energia",
    "live_circ_awake": "sveglio",
    "live_circ_drowsy": "assonnato",
    "live_circ_resting": "riposa",
    "live_circ_reason_nap": "pisolino: nessuno visto o sentito da un po'",
    "live_circ_reason_quiet_hours": "ore di quiete",
    "live_circ_reason_sleepiness": "ha sonno",
    "live_circ_reason_hold": "tenuto da un'app",
    "live_circ_off": "Il ritmo circadiano è spento.",
    "live_nap_next": "Prossimo pisolino",
    "live_nap_in": "tra {n}",
    "live_nap_held": "dovuto, c'è qualcuno",
    "live_quiet": "Ore di quiete",
    "live_quiet_active": "attive",
    "live_quiet_starts": "iniziano tra {n}",
    "live_quiet_ends": "finiscono tra {n}",
    "live_modes": "Modalità",
    "live_motors_on": "Motori attivi",
    "live_motors_off": "Motori spenti",
    "live_rest_napping": "Pisolino",
    "live_rest_resting": "Riposo",
    "live_rest_drowsy": "Assonnato",
    "live_alone": "Da solo: sta fermo",
    "live_online": "In linea",
    "live_offline": "Fuori linea",
    "live_audio_egress": "L'audio del microfono può uscire dal robot (percorso realtime)",
    "live_paused": "In pausa a motori spenti",
    "live_paused_none": "Niente in pausa",
    "live_part_app_tick": "comportamento",
    "live_part_vision": "visione",
    "live_part_light_reader": "lettura della luce",
    "live_part_listener": "ascolto",
    "live_part_microphone": "microfono",
    "live_in_view": "Persone in vista",
    "live_persona": "Personalità",
    "live_conversation": "Conversazione",
    "live_phase_idle": "In attesa",
    "live_phase_listening": "In ascolto",
    "live_phase_thinking": "Sta pensando",
    "live_phase_speaking": "Sta parlando",
    "live_activity": "Cosa succede",
    "live_activity_now": "Adesso",
    "live_activity_recent": "Ultime decisioni, dalla più recente",
    "live_activity_empty": "Ancora niente da spiegare.",
    "live_activity_note": (
        "Motivi e numeri. Mentre suona la radio e la trascrizione dal vivo è attiva, anche le "
        "parole che il robot o il server hanno sentito senza rispondere, di chiunque nella "
        "stanza o della radio; tenuti in memoria finché questa scheda è attiva."
    ),
    "live_activity_count": "x{n}",
    "live_status_asleep": "Motori spenti",
    "live_status_answering": "Sta rispondendo",
    "live_status_cut": "Interrotto da chi parlava",
    "live_status_waiting": "Aspetta la risposta",
    "live_status_sending": "Sta mandando al cloud quello che hai detto",
    "live_status_listening": "In ascolto",
    "live_status_offline": "Offline: la rete non c'è",
    "live_status_cloud_down": "Voce cloud non disponibile",
    "live_status_napping": "Fa un pisolino: nessuno visto o sentito da un po'",
    "live_status_resting": "Riposa (ritmo circadiano)",
    "live_status_alone": "Da solo: nessuno visto o sentito, sta fermo",
    "live_status_idle": "In attesa",
    "live_note_offline": "La rete non c'è.",
    "live_note_cloud_down": "La voce cloud non è disponibile ({reason}).",
    "live_yes": "sì",
    "live_no": "no",
    "live_none": "-",
    "live_ev_unknown": "{kind}: {reason}",
    "live_ev_cue_fallback": "Suono di ripiego: {why}",
    "live_ev_cue_not_heard": "Suono di non capito: {why}",
    "live_ev_cue_offline": "Suono di offline: {why}",
    "live_ev_cue_listening": "Segnale di ascolto: {why}",
    "live_why_offline": "la rete non c'è",
    "live_why_no_transcript": "il cloud non ha rimandato quello che hai detto",
    "live_why_audio_sent": "quello che hai detto è andato al cloud",
    "live_why_no_voice": "la voce cloud non poteva rispondere e non c'è una voce locale",
    "live_why_no_route": "nessuna rotta poteva rispondere",
    "live_why_error": "il turno è fallito",
    "live_why_no_text": "la risposta non aveva parole",
    "live_why_realtime_lost": "la sessione cloud si è persa durante la risposta",
    "live_fail_refused": "il cloud ha rifiutato la risposta ({detail})",
    "live_fail_closed": "la sessione cloud si è chiusa ({detail})",
    "live_fail_no_session": "nessuna sessione cloud ({detail})",
    "live_fail_not_ready": "la voce cloud non era pronta ({detail})",
    "live_fail_exception": "il turno è fallito ({detail})",
    "live_ev_reset_after": "sessione azzerata ({reset})",
    "live_res_disabled": "non suonato: i segnali sono spenti",
    "live_res_muted": "non suonato: dorme o è in pausa",
    "live_res_unsupported": "non suonato: questo robot non ha il segnale",
    "live_res_sound_dropped": "solo il gesto: l'altoparlante ha scartato il suono",
    "live_res_sound_skipped": "solo il gesto: qualcuno stava parlando",
    "live_res_skipped": "non suonato: qualcuno stava parlando",
    "live_res_dropped": "non suonato: l'altoparlante era occupato",
    "live_res_gesture_only": "solo il gesto: il robot chiede con parole sue",
    "live_ev_unanswered_no_window": "Senza risposta: manca la parola di attivazione",
    "live_ev_unanswered_other_speaker": (
        "Senza risposta: dopo la parola di attivazione ha parlato un altro"
    ),
    "live_ev_unanswered_no_face_at_voice": "Senza risposta: la voce non veniva da un volto",
    "live_ev_unanswered_not_facing": (
        "Senza risposta: non guardavi il robot (testa girata di {yaw_deg} gradi, limite "
        "{limit_deg} gradi)"
    ),
    "live_ev_unanswered_not_facing_busy": (
        "Senza risposta: CPU occupata, la rotazione della testa non era affidabile"
    ),
    "live_ev_unanswered_not_facing_none": (
        "Senza risposta: non guardavi il robot (nessuna rotazione della testa misurata)"
    ),
    "live_ev_unanswered_no_facing_data": (
        "Senza risposta: nessun dato sullo sguardo (nessuna rotazione della testa misurata)"
    ),
    "live_ev_unanswered_music": "Senza risposta: c'è musica, serve la parola di attivazione",
    "live_ev_unanswered_media": (
        "Senza risposta: suona la radio e la parola di attivazione non è stata sentita (né, "
        "dove la politica lo consente, una voce da un volto che guarda il robot)"
    ),
    "live_ev_unanswered_media_unconfirmed": (
        "Senza risposta: suona la radio e nelle parole del server non c'era la parola di "
        "attivazione"
    ),
    "live_ev_heard": "il server ha sentito: «{heard}»",
    "live_ev_heard_local": "il robot ha sentito: «{heard}»",
    "live_ev_unanswered_skipped": (
        "Senza risposta: il modello cloud l'ha ignorata (conversazione: {conversation})"
    ),
    "live_ev_unanswered_skipped_late": (
        "Interrotto: il modello cloud l'ha ignorata dopo aver iniziato a rispondere "
        "(conversazione: {conversation})"
    ),
    "live_ev_unanswered_stop_consumed": (
        "Senza risposta: era lo stop che aveva già fermato il robot"
    ),
    "live_ev_unanswered_replaced": "Senza risposta: una frase più recente ha preso il suo posto",
    "live_conv_none": "nessuna",
    "live_conv_in_progress": "in corso",
    "live_conv_addressed": "rivolta al robot",
    "live_ev_bargein_cut": (
        "Interrotto da chi parlava (confermato da {confirmed}): livello {level_db} dB, robot "
        "in riproduzione {robot_playing}, testa in movimento {moving}, eco {echo_corr}"
    ),
    "live_ev_bargein_cut_own": (
        "Chi parlava ha interrotto un suono del robot (un canticchiare o un segnale; confermato "
        "da {confirmed}): livello {level_db} dB, eco {echo_corr}"
    ),
    "live_ev_bargein_released": (
        "Voce abbassata, poi ripristinata ({released_by}): livello {level_db} dB, robot in "
        "riproduzione {robot_playing}, eco {echo_corr}"
    ),
    "live_ev_bargein_released_noduck": (
        "Qualcuno ha parlato sopra il robot, non abbastanza per interromperlo ({released_by}): "
        "livello {level_db} dB, robot in riproduzione {robot_playing}, eco {echo_corr}"
    ),
    "live_ev_session_reset": "Sessione cloud azzerata: {why}",
    "live_reset_pending_calls": (
        "una chiamata a uno strumento è rimasta aperta (function_call_output_pending)"
    ),
    "live_reset_expired": "una risposta vecchia non è mai partita",
    "live_reset_input_reset": "l'audio in ingresso è andato fuori passo",
    "live_ev_session_reconnected": "Sessione cloud ricollegata",
    "live_ev_session_connect_failed": "Collegamento al cloud fallito ({why})",
    "live_ev_session_lost": "Sessione cloud persa ({why})",
    "live_ev_session_server_error": "Errore del server cloud: {code}",
    "live_ev_session_go_away": "Sessione cloud in chiusura: ricollegata appena libera",
    "live_ev_session_idle_close": "Sessione cloud inattiva chiusa: il prossimo turno la ricollega",
    "live_ev_session_language_refused": (
        "Il cloud ha rifiutato la lingua della trascrizione: collegata senza"
    ),
    "live_ev_audio_transcript_timeout": "Nessuna trascrizione dal cloud entro {timeout_s} s",
    "live_ev_facing_cpu_high": (
        "Controllo dello sguardo saltato: CPU al {cpu_percent}% (limite {cpu_max_percent}%)"
    ),
    "live_ev_alone_start": "Nessuno visto o sentito da un po': ha smesso di guardarsi intorno",
    "live_ev_alone_face": "Ha visto un volto: torna a guardarsi intorno",
    "live_ev_alone_sound": "Ha sentito un suono: torna a guardarsi intorno",
    "live_ev_nap_start": "Nessuno visto o sentito da un po': fa un pisolino",
    "live_ev_nap_face": "Ha visto un volto: si sveglia dal pisolino",
    "live_ev_nap_speech": "Ha sentito parlare: si sveglia dal pisolino",
    "live_ev_nap_light": "Si è accesa la luce: si sveglia dal pisolino",
    "live_ev_nap_motion": "Ha visto qualcosa muoversi: si sveglia dal pisolino",
    "live_ev_nap_loud": "Ha sentito un rumore forte: si sveglia dal pisolino",
    "live_ev_media_fist_stop": "Un pugno mostrato per {held_s} s: ha fermato la radio",
    "live_ev_media_voice_stop": "Detto di fermare la musica, nome non sentito: ha fermato la radio",
    "live_ev_media_face_wake": (
        "Una voce da un volto che guarda il robot sopra la radio: inviata, decidono le parole "
        "del server"
    ),
    "live_ev_turn_ok": "Ha risposto ({voice})",
    "live_voice_realtime": "voce cloud",
    "live_voice_local": "voce locale",
    "live_ev_turn_skip_refused": "Salto rifiutato: uno strumento aveva già agito in questo turno",
    "live_ev_turn_tone_invalid": "Tono di voce ignorato: non è uno dei toni previsti",
    "live_ev_turn_not_heard": "Senza risposta: quello che hai detto non è tornato",
    "live_ev_turn_offline": "Senza risposta: offline",
    "live_ev_turn_no_voice": "Senza risposta: nessuna voce poteva dirlo",
    "live_ev_turn_no_route": "Senza risposta: nessuna rotta poteva rispondere",
    "live_ev_turn_error": "Il turno è fallito",
    "live_ev_turn_no_text": "La risposta non aveva parole",
    "live_ev_turn_realtime_lost": "Sessione cloud persa durante la risposta",
    "live_ev_turn_interrupted": "Risposta interrotta",
    "live_ev_turn_skipped": "Ignorata dal modello cloud",
    "live_ev_turn_stopped": "Fermato su richiesta",
    "live_ev_turn_confirmed": "Preferenza salvata",
    "live_ev_turn_declined": "Preferenza non salvata",
    "live_ev_turn_capped": "Ha risposto, giri di strumenti limitati",
    "live_ev_reply_retry": "Risposta persa: riprovo ({attempt} di {limit})",
    "live_ev_reply_recovered": "Risposta recuperata",
    "live_ev_reply_gave_up": "Risposta persa: mi scuso",
    "live_ev_reply_backup": "Risposta persa: ha risposto la chat di riserva",
    "live_ev_surroundings_described": "Immagine della stanza descritta",
    "live_ev_surroundings_cut": (
        "La risposta di una route immagini ha finito i token, si prova la successiva"
    ),
    "live_ev_surroundings_views_missing": "Niente immagine della stanza, vista senza fotogramma",
    "live_ev_surroundings_unsupported": "Una route immagini ha rifiutato l'immagine (400 o 415)",
    "live_ev_surroundings_failed": "Descrizione dell'immagine della stanza fallita",
    "live_ev_surroundings_paused": "Immagini della stanza in pausa dopo errori ripetuti",
    "live_ev_surroundings_offline": "Nessuna immagine della stanza, offline",
    "live_ev_surroundings_asleep": "Nessuna immagine della stanza, il robot dorme o riposa",
    "live_ev_surroundings_music": "Nessuna immagine della stanza, suona la radio",
    "live_ev_surroundings_busy": "Nessuna immagine della stanza, occupato",
    "live_ev_surroundings_interval": "Nessuna immagine della stanza, l'ultima è troppo recente",
    "live_ev_surroundings_route_unavailable": "Niente immagine della stanza, route non disponibile",
    "live_ev_surroundings_no_vision": "Nessuna immagine della stanza, niente camera o JPEG",
    "live_ev_surroundings_daily_limit": (
        "Nessuna immagine della stanza: limite di oggi raggiunto o ogni route immagini ha "
        "rifiutato oggi"
    ),
    "route_images": "Vede immagini (descrive a parole le istantanee della camera)",
    "route_images_title": "Vede immagini: {name}",
    "route_images_on": "Attiva",
    "route_images_off": "Disattiva",
    "route_images_on_message": (
        "Le immagini della stanza usciranno dal robot verso {name}: ogni tanto il robot si "
        "guarda intorno e invia alcune viste della camera unite in un'unica immagine. I volti "
        "rilevati sono coperti; un volto che la camera non vede no. Controlla i termini del "
        "fornitore: alcuni escludono i minori di 18 anni. Torna solo testo."
    ),
    "route_images_off_message": "{name} non riceve più istantanee della camera.",
    "route_images_state_on": "Istantanee attive",
    "route_images_state_skipped": "Saltata fino a domani: oggi ha risposto 429, 400 o 415",
    "route_images_state_paused": "Istantanee in pausa dopo errori ripetuti",
    "route_images_state_no_vision": "Su questo robot manca la camera o il codificatore",
    "route_images_state_offline": "Offline: ora non esce nessuna istantanea",
    "route_images_state_daily_limit": "Limite di istantanee di oggi raggiunto; riprendono domani",
    "route_images_state_route_unavailable": "Route non disponibile (chiave, budget o rete)",
    "route_images_rank": (
        "Priorità {n} di {total}: le immagini della stanza vanno alla prima route per "
        "priorità disponibile e che oggi non ha rifiutato"
    ),
    "route_images_up": "Sposta su",
    "route_images_down": "Sposta giù",
    "route_images_order_title": "Priorità delle route per le immagini: {name}",
    "route_images_order_message": (
        "{name} passa a priorità {n} di {total}. Cambia solo l'ordine: le route, i loro "
        "indirizzi e modelli restano come sono."
    ),
    "route_images_order_confirm": "Sposta",
    "route_images_moved": "{name} ora ha priorità {n} di {total}.",
    "live_surroundings": "Ambiente",
    "live_surr_state_on": "Istantanee attive",
    "live_surr_state_off": "Istantanee spente",
    "live_surr_state_paused": "In pausa",
    "live_surr_state_no_vision": "Nessuna camera",
    "live_surr_state_offline": "Offline",
    "live_surr_state_route_unavailable": "Route non disponibile",
    "live_surr_state_daily_limit": "Tetto di oggi raggiunto o ogni route immagini ha rifiutato",
    "live_surr_routes": "Route immagini",
    "live_surr_route_ready": "pronta",
    "live_surr_route_skipped": "saltata fino a domani ({code})",
    "live_surr_route_paused": "in pausa per {n} s",
    "live_surr_via": "tramite {route}",
    "live_surr_paused": "In pausa per {n} s dopo errori ripetuti.",
    "live_surr_last": "Ultima inviata",
    "live_surr_last_value": "{views}, {n} s fa, {kb} KB, nitidezza {score}",
    "live_surr_views": "{views} viste su {span}°",
    "live_surr_none": "Ancora nulla inviato.",
    "live_surr_room": "Stanza",
    "live_surr_image_alt": "L'ultima immagine della stanza inviata, viste da sinistra a destra",
    "live_surr_outcome": "Esito",
    "live_surr_outcome_describing": "in attesa della descrizione",
    "live_surr_outcome_described": "descritta",
    "live_surr_outcome_failed": "non riuscita",
    "live_surr_outcome_unsupported": "la route ha rifiutato l'immagine (HTTP 400 o 415)",
    "live_surr_outcome_daily_limit": (
        "limite di oggi: tetto giornaliero raggiunto o la route ha risposto 429"
    ),
    "live_surr_outcome_offline": "offline",
    "live_surr_outcome_route_unavailable": "route non disponibile",
    "live_surr_detail_timeout": "tempo scaduto",
    "live_surr_detail_empty": "risposta vuota",
    "live_surr_detail_cut": "risposta vuota: finito il limite di token",
    "live_surr_cut": "tagliata dal limite di token: {routes}",
    "live_surr_detail_error": "errore",
    "live_surr_history": "Ultime {n} immagini della stanza",
    "live_surr_ago": "{n} s fa",
    "live_surr_loading": "Caricamento dell'immagine…",
    "live_ev_expression_spoken": "Ha reagito con parole sue: {situation}",
    "live_ev_expression_gesture_only_music": (
        "Musica in corso: solo un gesto, nessuna parola ({situation})"
    ),
    "live_ev_expression_dropped_stale": "Reazione lasciata cadere, troppo tardi: {situation}",
    "live_ev_expression_dropped_busy": (
        "Reazione lasciata cadere, la conversazione è rimasta occupata: {situation}"
    ),
    "live_ev_expression_dropped_asleep": "Reazione lasciata cadere, il robot riposa: {situation}",
    "live_ev_expression_dropped_cooldown": "Reazione saltata, detta da poco: {situation}",
    "live_ev_expression_dropped_replaced": "Reazione sostituita da una più recente: {situation}",
    "live_ev_expression_offline_line": "Offline: ha detto la frase fissa ({situation})",
    "live_ev_expression_cue": "Offline: un segnale al posto delle parole ({situation})",
    "live_ev_expression_offline_silent": "Offline: nessuna reazione ({situation})",
    "live_ev_expression_dropped_session": (
        "Nessun saluto, una conversazione è aperta: {situation}"
    ),
    "live_route": "Rotta",
    "live_route_pending": "in connessione",
    "live_elapsed": "In attesa da {n} s",
    "live_attention": "In vista",
    "live_people": "Persone: {n}",
    "live_nobody": "Nessuno in vista.",
    "live_unknown": "Sconosciuto",
    "live_gaze": "sguardo su di lui",
    "live_more": "e altri {n}",
    "live_more_one": "e un altro",
    "live_reflexes": "Riflessi",
    "live_reflex_last": "Ultimo: {name}, {n} s fa",
    "live_reflex_none": "Nessuno finora.",
    "live_motion": "Movimento",
    "live_imu": "IMU",
    "live_imu_off": "Questo robot non ha una IMU.",
    "live_imu_tilted": "inclinato",
    "live_imu_level": "in piano",
    "live_imu_picked_up": "sollevato",
    "live_imu_on_base": "sulla base",
    "live_imu_errors": "Errori di lettura",
    "live_beat": "Battito",
    "live_tempo": "Tempo",
    "live_bpm": "{n} BPM",
    "live_music": "Musica",
    "live_music_confidence": "Fiducia",
    "live_dance": "Danza",
    "live_dance_state_active": "attiva",
    "live_dance_state_idle": "ferma",
    "live_dance_source": "Sorgente",
    "live_dance_source_room": "musica in stanza",
    "live_dance_source_own": "suono proprio",
    "live_dance_source_free": "musica senza battito leggibile",
    "live_dance_bob": "Su e giù",
    "live_dance_sway": "Oscillazione",
    "live_dance_accent": "Accento",
    "live_dance_accent_ago": "{n} s fa",
    "live_dance_accent_ago_min": "{n} min fa",
    "live_dance_accent_ago_h": "{n} h fa",
    "live_motion_writing": "Scrive le pose",
    "live_motion_external": "Controllo esterno",
    "live_motion_motors_off": "Motori spenti",
    "live_motion_held": "Fermo: obiettivo irraggiungibile",
    "live_system": "Sistema",
    "live_cpu_temp": "Temperatura CPU: {n} °C",
    "live_cpu_temp_none": "Temperatura CPU: non disponibile",
    "live_cpu_load": "Carico CPU: {n} %",
    "live_cpu_freq": "Frequenza CPU: {n} MHz",
    "live_cpu_freq_max": "Frequenza CPU: {n} di {max} MHz",
    "live_memory": "Memoria usata: {n} %",
    "live_swap": "Swap usato: {n} %",
    "live_disk": "Disco: {free} GB liberi ({n} % usato)",
    "live_wifi": "Wi-Fi: {n} dBm, qualità del collegamento {q}",
    "live_process_cpu": "CPU di RoboEmot: {n} %",
    "live_process_mem": "Memoria di RoboEmot: {mb} MB, {n} thread",
    "live_process_mem_one": "Memoria di RoboEmot: {mb} MB, {n} thread",
    "live_throttle": "Limitazioni",
    "live_throttle_ok": "Nessuna",
    "live_throttle_active": "Ora: {names}",
    "live_throttle_past": "Dall'avvio: {names}",
    "live_throttle_flag_under_voltage": "sottotensione",
    "live_throttle_flag_arm_frequency_capped": "frequenza limitata",
    "live_throttle_flag_throttled": "rallentamento",
    "live_throttle_flag_soft_temperature_limit": "limite termico morbido",
    "live_levels": "Livelli audio",
    "live_levels_note": "Solo livelli: nessun suono lascia il robot e nessuno viene conservato.",
    "live_mic": "Microfono",
    "live_out": "Uscita del robot",
    "live_db": "{n} dBFS",
    "live_floor": "Rumore di fondo: {n} dBFS",
    "live_level_paused": "in pausa, motori spenti",
    "live_level_no_data": "nessun segnale",
    "live_level_unavailable": "non disponibile",
    "live_transcript": "Conversazione",
    "live_transcript_note": (
        "Resta solo nella memoria del robot, non viene mai salvata. I nomi compaiono come "
        "li ha la conversazione."
    ),
    "live_transcript_off": (
        "La trascrizione è spenta, quindi non si conserva nulla. Per attivarla apri "
        "Impostazioni, cerca webui.live.transcript e attivala. Vale subito; spegnerla "
        "cancella quanto conservato."
    ),
    "live_transcript_empty": "Ancora nulla di detto.",
    "live_transcript_user": "Sentito",
    "live_transcript_user_robot": "Sentito (robot)",
    "live_transcript_user_cloud": "Sentito (cloud)",
    "live_transcript_robot": "Detto",
    "live_transcript_event": "Evento",
    "live_transcript_cut": "interrotto",
    "live_transcript_clear": "Cancella",
    "live_prompts": "Prompt LLM",
    "live_prompts_note": (
        "Le richieste di chat della conversazione a un LLM cloud e i frame della sua sessione "
        "realtime, così come inviati: nomi con alias, audio riassunto, mai una chiave o un "
        "indirizzo. Le verifiche delle route e le anteprime della voce non compaiono. Resta "
        "solo nella memoria del robot, non viene mai salvata."
    ),
    "live_prompts_off": (
        "Il registro dei prompt LLM è spento, quindi non si conserva nulla. Per attivarlo apri "
        "Impostazioni, cerca webui.live.prompts e attivalo. Vale subito; spegnerlo cancella "
        "quanto conservato."
    ),
    "live_prompts_empty": "Nessuna richiesta inviata finora.",
    "live_prompts_clear": "Cancella",
    "err_live_disabled": "La scheda Live è spenta.",
    "err_live_unavailable": "La scheda Live non è disponibile su questo robot.",
    "live_video": "Videocamera",
    "live_video_alt": "Immagine dal vivo della telecamera",
    "live_video_pause": "Pausa",
    "live_video_resume": "Riprendi",
    "live_video_paused": "In pausa.",
    "live_video_note": (
        "Un'immagine ferma aggiornata alcune volte al secondo, con i riquadri dei volti e i "
        "nomi delle persone che il robot conosce. Si vede solo in questa pagina e non viene "
        "mai salvata. Il robot non si sveglia e non si muove per questo."
    ),
    "live_video_off": (
        "L'anteprima della telecamera è spenta. Per accenderla apri Impostazioni, cerca "
        "webui.live.video e attivala. Vale subito. Finché qualcuno la guarda, ogni pagina "
        "aperta mostra un avviso."
    ),
    "live_video_banner": "Visione video in diretta attiva",
    "joint_fault": "{name} non risponde. Spegni il robot, libera {part}, poi riaccendi il robot.",
    "joint_fault_part": "il giunto",
    "err_video_off": "L'anteprima della telecamera è spenta.",
    "err_video_asleep": "Il robot dorme, quindi la telecamera è spenta.",
    "err_video_no_vision": "La visione non è attiva su questo robot, quindi non c'è immagine.",
    "err_video_no_frame": "In attesa della prossima immagine della telecamera.",
    "err_video_stale": "La telecamera non invia una nuova immagine da un po'.",
    "err_cross_site": "L'immagine della telecamera è servita solo a questa pagina.",
    "live_video_idle": (
        "L'anteprima si è fermata dopo un po' senza attività su questa pagina. Premi Riprendi."
    ),
    "tab_routes": "Modelli",
    "tab_settings": "Impostazioni",
    "settings_intro": (
        "Ogni campo di configurazione, con il valore attuale e il livello che lo decide. Ogni "
        "modifica chiede il PIN operatore e vale subito. Una modifica che allenta una regola di "
        "sicurezza viene invece salvata nel file di configurazione dell'app e resta dopo un "
        "riavvio."
    ),
    "settings_core": "Nucleo",
    "settings_purpose_safety": "Sicurezza",
    "settings_purpose_voice": "Voce e conversazione",
    "settings_purpose_behaviour": "Comportamento ed emozioni",
    "settings_purpose_perception": "Percezione",
    "settings_purpose_motion": "Movimento",
    "settings_purpose_models": "Modelli e privacy",
    "settings_purpose_system": "Sistema",
    "settings_purpose_other": "Altro",
    "settings_advanced": "Avanzate",
    "settings_robot": "Robot",
    "settings_nav": "Gruppi di impostazioni",
    "settings_search": "Cerca",
    "settings_search_hint": "Per percorso o descrizione.",
    "settings_changed_only": "Solo modificate",
    "settings_matches": "{n} impostazioni mostrate",
    "settings_matches_one": "{n} impostazione mostrata",
    "settings_source_runtime": "Runtime",
    "settings_source_derived": "Derivato",
    "settings_source_app": "File dell'app",
    "settings_source_preset": "Preset",
    "settings_source_manifest": "Manifesto del robot",
    "settings_source_defaults": "Predefiniti",
    "settings_source_schema": "Integrato",
    "settings_source_config": "Configurazione",
    "settings_restart": "Riavvia RoboEmot",
    "settings_restart_hint": (
        "Le impostazioni con «Riavvio necessario» valgono dopo il riavvio di RoboEmot."
    ),
    "settings_restart_pending": "Le modifiche salvate attendono un riavvio.",
    "settings_restart_title": "Riavviare RoboEmot?",
    "settings_restart_message": (
        "RoboEmot si ferma e riparte. Questa pagina non sarà raggiungibile per un attimo e "
        "dovrai accedere di nuovo. Cosa succede:"
    ),
    "settings_restart_confirm": "Riavvia",
    "settings_restart_started": (
        "Riavvio in corso. Attendi qualche secondo, poi ricarica la pagina e accedi di nuovo."
    ),
    "settings_restart_effect_zero_pose": "Il robot va in posa zero quando l'app si è fermata.",
    "settings_restart_effect_remote_session_drop": "Una sessione video o audio remota può cadere.",
    "settings_restart_effect_kill_on_timeout": (
        "Se RoboEmot non si ferma entro {timeout_s} s, viene terminato."
    ),
    "err_restart_unavailable": "Al momento RoboEmot non può essere riavviato da qui.",
    "settings_restart_badge": "Riavvio necessario",
    "settings_restart_goto": "Vai a Riavvia RoboEmot",
    "settings_restart_needed": "Riavvia RoboEmot perché abbia effetto.",
    "settings_not_measured": "non misurato",
    "settings_show_all": "Mostra tutte e {n}",
    "settings_private": "Privata",
    "settings_secret": "Segreta",
    "settings_readonly": "Sola lettura",
    "settings_json_readonly": "Valore strutturato: si modifica nel file di configurazione.",
    "settings_null": "Nessun valore (null)",
    "settings_null_only": "Solo senza valore (null)",
    "settings_choice_none": "(nessuno)",
    "settings_choice_invalid": "{value} (non valido)",
    "settings_choice_invalid_hint": (
        "Il valore salvato non è tra le scelte attuali: scegline uno per sostituirlo."
    ),
    "settings_route_move_message": (
        "Se questa route ha una chiave API, salvando la chiave viene inviata a {host}. "
        "Inserisci il PIN per consentirlo."
    ),
    "settings_write_only_hint": (
        "L'indirizzo attuale contiene credenziali e non viene mostrato. Scrivi un nuovo indirizzo "
        "completo per sostituirlo; non può contenere credenziali."
    ),
    "settings_slider": "Cursore di {path}",
    "settings_range_between": "Valori ammessi: da {min} a {max}.",
    "settings_range_min": "Valori ammessi: {min} o più.",
    "settings_range_above": "Valori ammessi: più di {min}.",
    "settings_range_above_max": "Valori ammessi: più di {min}, fino a {max}.",
    "settings_range_max": "Valori ammessi: fino a {max}.",
    "settings_unit": "Unità: {unit}.",
    "settings_range_error": "Il valore è fuori dall'intervallo ammesso. {range}",
    "settings_tuple_item": "Valore {n} di {total}",
    "settings_new_item": "Nuova voce",
    "settings_remove_n": "Rimuovi la riga {n}",
    "settings_dict_key": "Chiave",
    "settings_dict_value": "Valore",
    "settings_add_entry": "Aggiungi voce",
    "settings_entry_name": "Nome",
    "settings_remove_entry": "Rimuovi voce",
    "settings_no_entries": "Nessuna voce.",
    "settings_reveal_message": (
        "Mostra le impostazioni private (privacy, posizione). Restano in questa pagina "
        "finché non esci o ricarichi."
    ),
    "settings_reset_layer": "Torna al livello inferiore",
    "settings_reset_done": "Ripristinato.",
    "settings_entry_added": "Voce aggiunta.",
    "settings_entry_removed": "Voce rimossa.",
    "settings_layer_runtime": "Applicata subito.",
    "settings_layer_app": (
        "Salvata in modo permanente nel file di configurazione dell'app: una regola di sicurezza "
        "è stata allentata e resta dopo un riavvio."
    ),
    "err_key_duplicate": "Due righe usano la stessa chiave.",
    "settings_default": "Predefinito",
    "settings_save": "Salva",
    "voice_switch": "Fornitore della voce",
    "voice_switch_hint": (
        "Una scelta imposta insieme tutte le impostazioni della voce. Personalizzata: le "
        "impostazioni della voce non corrispondono a nessuna scelta; sceglierne una le sostituisce."
    ),
    "voice_choice_local": "Voce locale (Piper e Vosk, sul robot)",
    "voice_choice_platform": "{label} (route {route})",
    "voice_choice_direct": "Route {route} (diretta)",
    "voice_choice_custom": "Personalizzata",
    "voice_choice_unavailable": "{choice}: {reason}",
    "voice_reason_secret_missing": "serve il segreto {secret}",
    "voice_reason_models_missing": "i modelli di Piper e Vosk non sono installati",
    "voice_reason_piper_missing": "Piper non è installato (reinstalla con --piper)",
    "voice_switch_pin_title": "Passa la voce a {choice}",
    "voice_switch_pin_message": (
        "Inserisci il PIN per vedere cosa cambia. Non viene salvato nulla finché non confermi."
    ),
    "voice_switch_show": "Mostra le modifiche",
    "voice_switch_diff": "Queste impostazioni cambiano insieme, in un solo salvataggio:",
    "voice_switch_line": "{path}: {old} → {new}",
    "voice_switch_opt_in": (
        "Consenso privacy (SPEC 12): {paths}. Se attivo, l'audio del microfono lascia il robot "
        "verso il server della route, voce di un bambino compresa."
    ),
    "voice_switch_opt_out": (
        "Consenso privacy disattivato (SPEC 12): {paths}. L'audio del microfono non lascia più il "
        "robot verso il server di una route."
    ),
    "voice_switch_audio_to": "Con il consenso attivo, l'audio degli enunciati va a {provider}.",
    "voice_switch_unaddressed": (
        "Lo stesso consenso permette al robot di inviare ogni segmento di parlato che sente da "
        "sveglio, non solo quello rivolto a lui (una televisione, persone che parlano tra loro), "
        "una volta attivati i turni del server."
    ),
    "voice_switch_confirm": "Cambia",
    "voice_switch_same": "La voce usa già questa scelta.",
    "voice_switch_unrevealed": (
        "I consensi privacy sono privati: questa scelta li ignora finché non usi Mostra con il PIN."
    ),
    "settings_edited": "Modificata",
    "settings_add": "Aggiungi voce",
    "settings_remove": "Rimuovi",
    "settings_admin": "Admin",
    "settings_reveal": "Mostra con il PIN",
    "settings_hidden": ("Nascosto: le impostazioni su privacy e posizione si mostrano con il PIN."),
    "settings_admin_hint": "Rilevante per la sicurezza. Il PIN operatore vale come PIN admin.",
    "settings_pin_title": "Conferma la modifica",
    "settings_not_persisted": "È attiva ma non salvata su disco: termina al prossimo riavvio.",
    "settings_not_applied": (
        "Salvata, ma una parte del robot non ha preso il nuovo valore: riavvia l'app per "
        "applicarla."
    ),
    "settings_unchanged": "Nessuna modifica.",
    "settings_none": "Nessuna impostazione si può modificare dalla web UI.",
    "err_routes_unavailable": "I modelli non sono disponibili.",
    "err_route_unknown": "Modello sconosciuto.",
    "err_route_busy": "Un altro controllo è in corso. Riprova tra poco.",
    "err_preview_rate": (
        "Un campione della voce di questo modello è stato chiesto un attimo fa. Aspetta "
        "qualche secondo."
    ),
    "err_route_budget": "Il budget giornaliero di token del modello è esaurito.",
    "err_route_kind": "Questo tipo di modello non si può controllare.",
    "err_route_secret": "La chiave non è disponibile. Impostala sul robot: roboemot secrets set.",
    "route_error_secret": "La chiave del modello non è disponibile.",
    "route_secret_set": "chiave {name}: impostata",
    "route_secret_missing": "chiave {name}: non impostata",
    "route_error_timeout": "Il controllo ha richiesto troppo tempo ed è stato fermato.",
    "route_error_budget": "Il budget giornaliero di token è finito durante il controllo.",
    "route_error_failed": "Non è stato possibile completare il controllo.",
    "route_error_provider": (
        "Nessun fornitore di sessioni in tempo reale per questo robot (modalità platform)."
    ),
    "route_error_no_extra": "L'extra realtime (websockets) non è installato.",
    "route_running": "Controllo in corso...",
    "routes_intro": (
        "Controllo di conformità di ogni modello LLM: streaming, chiamata di strumenti, latenza "
        "del primo token e italiano. È solo informativo: non abilita né blocca un modello e usa "
        "token dal budget giornaliero del modello."
    ),
    "routes_none": "Nessun modello LLM configurato.",
    "route_add_title": "Aggiungi un modello",
    "route_add_intro": (
        "Un modello è un servizio compatibile OpenAI con cui il robot può parlare. La chiave si "
        "sceglie tra quelle salvate qui sotto; non si scrive mai in questo modulo. Le modifiche "
        "chiedono il PIN operatore e valgono subito."
    ),
    "route_name": "Nome",
    "route_url": "Indirizzo base",
    "route_url_keep": "Lascia vuoto per non cambiarlo",
    "route_url_placeholder": "https://api.example.com/v1",
    "route_url_hint_edit": "L'indirizzo salvato non viene mostrato se contiene credenziali.",
    "route_model": "Modello",
    "route_locality": "Dove gira il modello",
    "route_locality_auto": "Automatico",
    "route_locality_local": "Locale (rete di casa)",
    "route_locality_cloud": "Cloud",
    "route_locality_hint": (
        "Un modello su questa macchina o sulla rete di casa vede i nomi veri. Configurarne uno "
        "richiede il file di configurazione; da qui si accettano solo modelli cloud."
    ),
    "route_kind": "Tipo",
    "route_kind_chat": "Chat (testo)",
    "route_kind_realtime": "Voce in tempo reale",
    "route_kind_hint": (
        "Un modello voce in tempo reale riceve audio via WebSocket al suo indirizzo + /realtime; "
        "le conversazioni non lo usano come modello di chat. Cambiarlo dopo, su un modello con "
        "chiave, richiede il file di configurazione."
    ),
    "route_protocol": "Protocollo in tempo reale",
    "route_protocol_openai_realtime": "OpenAI realtime",
    "route_protocol_gemini_live": "Gemini Live",
    "route_protocol_hint": (
        "Solo per un modello voce in tempo reale. Gemini Live si collega all'indirizzo così com'è "
        "(wss://) e richiede la modalità diretta e i turni decisi dal robot. Cambiarlo dopo "
        "significa cambiare anche l'indirizzo, quindi richiede il file di configurazione."
    ),
    "route_presets": "Parti da una configurazione pronta",
    "route_presets_hint": (
        "Una configurazione pronta compila il modulo qui sotto. La sua chiave si salva nella "
        "scheda chiavi API con il nome che mostra. Dopo l'aggiunta, scegli la voce nella scheda "
        "del modello, dove si può ascoltare."
    ),
    "route_preset_key_missing": (
        "Salva prima la chiave {name} nella scheda chiavi API qui sotto, con quel nome. Questo "
        "modulo tiene la configurazione scelta."
    ),
    "route_timeout_invalid": (
        "Il tempo massimo di connessione non è un numero. Correggilo o lascialo vuoto."
    ),
    "route_timeout": "Tempo massimo di connessione (s)",
    "route_timeout_hint": (
        "Solo per un modello voce in tempo reale: quanto può durare la connessione della sua "
        "sessione. Vuoto usa l'impostazione condivisa del tempo reale."
    ),
    "route_voice": "Voce",
    "route_voice_hint": (
        "Solo per un modello voce in tempo reale: il nome della voce del server. Scegli una "
        "voce nota o scrivi un altro nome. Vuoto usa l'impostazione condivisa della voce in "
        "tempo reale."
    ),
    "voice_preview_play": "Ascolta la voce",
    "voice_preview_busy": "Chiedo al server di dire la frase di prova…",
    "voice_preview_played": "Riproduco {voice}. Salva il modello per tenere questa voce.",
    "voice_preview_default": "la voce predefinita",
    "voice_preview_failed": "Nessun campione: l'anteprima non è riuscita ({code}).",
    "voice_preview_err_1008": (
        "Nessun campione: il server ha rifiutato la sessione (1008). Una chiave gratuita può "
        "permettere una sola sessione alla volta; riprova tra poco."
    ),
    "voice_preview_err_timeout": "Nessun campione: il server ci ha messo troppo. Riprova.",
    "voice_preview_err_connect_timeout": (
        "Nessun campione: la connessione ci ha messo troppo. Riprova."
    ),
    "voice_preview_err_no_audio": "Nessun campione: il server non ha mandato audio.",
    "voice_preview_err_audio_cap": (
        "Nessun campione: la risposta era più lunga di quanto l'anteprima permette."
    ),
    "voice_preview_err_tool_rounds_exceeded": (
        "Nessun campione: il server continuava a chiamare strumenti."
    ),
    "voice_preview_err_offline": "Nessun campione: il robot non è in rete.",
    "voice_preview_err_pseudonyms": (
        "Nessun campione: gli pseudonimi sono attivi, quindi un modello cloud non riceve nulla."
    ),
    "voice_preview_err_setup_unready": (
        "Nessun campione: non è stato possibile preparare la sessione."
    ),
    "voice_preview_err_provider": (
        "Nessun campione: nessun fornitore di sessione per questo modello."
    ),
    "voice_preview_err_no_extra": "Nessun campione: l'extra realtime non è installato.",
    "voice_preview_err_service_too_old": (
        "Nessun campione: il servizio voce è troppo vecchio per questo robot."
    ),
    "voice_preview_err_certificate_refused": (
        "Nessun campione: il certificato del servizio voce è cambiato o non è fidato."
    ),
    "voice_preview_err_voice_service": (
        "Nessun campione: un modello del servizio voce non si può ancora ascoltare."
    ),
    "voice_preview_err_failed": "Nessun campione: l'anteprima non è riuscita.",
    "voice_preview_err_decode": "Il campione è arrivato ma il browser non riesce a riprodurlo.",
    "route_key_hosts": (
        "Essendo un modello in tempo reale, può andare anche agli host sotto: {hosts}."
    ),
    "route_key": "Chiave",
    "route_key_none": "Nessuna chiave",
    "route_key_literal": "Una chiave scritta nel file di configurazione",
    "route_key_hint": (
        "Si possono scegliere solo chiavi salvate. Aggiungila nella scheda Chiavi API."
    ),
    "route_key_message": "La chiave verrà inviata a {host}. Inserisci il PIN per consentirlo.",
    "route_key_insecure": (
        "Questo indirizzo non è cifrato (http): la chiave attraverserà la rete in chiaro."
    ),
    "route_add": "Aggiungi modello",
    "route_save": "Salva modello",
    "route_edit": "Modifica",
    "route_remove": "Rimuovi",
    "route_remove_title": "Rimuovere il modello {name}?",
    "route_remove_message": "Il modello viene eliminato. La sua chiave resta nell'archivio.",
    "route_added": "Modello {name} aggiunto.",
    "route_saved": "Modello {name} salvato.",
    "route_partial": "Già salvato: {items}. Il resto non è stato inviato.",
    "route_removed": "Modello {name} rimosso.",
    "secrets_title": "Chiavi API",
    "secrets_intro": (
        "Le chiavi API sono salvate sul robot e qui si possono solo scrivere, mai rileggere: la "
        "pagina mostra il nome di una chiave e se un modello la usa, non il suo valore. Un "
        "modello si riferisce a una chiave con il suo nome."
    ),
    "secrets_none": "Nessuna chiave salvata.",
    "secret_name": "Nome",
    "secret_name_hint": (
        "Lettere, cifre, punto, trattino o underscore; inizia con una lettera o una cifra."
    ),
    "secret_value": "Chiave",
    "secret_value_hint": (
        "Si incolla una volta e il campo viene svuotato al "
        "salvataggio. La pagina non la mostra più."
    ),
    "secret_save": "Salva chiave",
    "secret_saved": "Chiave {name} salvata.",
    "secret_removed": "Chiave {name} rimossa.",
    "secret_remove": "Rimuovi",
    "secret_remove_title": "Rimuovere la chiave {name}?",
    "secret_remove_message": "La chiave viene cancellata dal robot. Non si può annullare.",
    "secret_used_by": "usata da {routes}",
    "secret_unused": "non usata da nessun modello",
    "secret_set": "impostata",
    "secret_unset": "non impostata",
    "secret_in_use_hint": "Prima scegli un'altra chiave, o nessuna chiave, su quei modelli.",
    "err_secrets_unavailable": "Le chiavi API non sono disponibili.",
    "err_secret_name_invalid": "Il nome della chiave non è valido.",
    "err_secret_value_invalid": (
        "La chiave deve avere caratteri ASCII visibili, senza spazi, e non essere troppo lunga."
    ),
    "err_secret_in_use": (
        "Un modello usa questa chiave. Prima scegli un'altra chiave su quel modello."
    ),
    "err_secret_unknown": "Chiave sconosciuta.",
    "err_secret_store": (
        "L'archivio delle chiavi non è utilizzabile. Controlla i permessi del file sul robot."
    ),
    "err_pseudonyms_unavailable": "L'elenco dei nomi non è disponibile.",
    "refused_title": "Nomi non sostituiti da alias",
    "refused_hint": (
        "I nomi dell'anagrafica che non possono essere sostituiti da un alias (senza lettere o "
        "cifre, una parola di un modello di alias, una parola del formato della richiesta, una "
        "barra rovesciata) arrivano ai modelli cloud così come sono. Rinominali per tenerli "
        "privati. Inserisci il PIN admin per vedere l'elenco."
    ),
    "refused_show": "Mostra i nomi",
    "refused_none": "Nessun nome viene inviato così com'è.",
    "refused_off": "Gli pseudonimi per i modelli cloud sono disattivati.",
    "route_check": "Controlla",
    "route_checking": "Controllo in corso...",
    "route_never": "Mai controllato",
    "route_ok": "Tutti i controlli superati",
    "route_failed": "Alcuni controlli falliti",
    "route_at": "Controllato {at}",
    "check_streaming": "Streaming",
    "check_tool_round_trip": "Chiamata di strumenti",
    "check_first_token_latency": "Latenza del primo token",
    "check_italian": "Risposta in italiano",
    "check_realtime_connect": "Connessione e session.updated",
    "check_realtime_first_audio": "Primo audio di un turno di testo",
    "check_realtime_item_delete": "Cancellazione di un elemento con id scelto dal robot",
    "check_realtime_tools": "Strumenti della sessione",
    "rt_mode": "Modalità",
    "rt_allocator_host": "Host dell'allocatore",
    "rt_connect_host": "Host di connessione",
    "rt_header_to_connect_host": "Chiave all'host di connessione",
    "rt_platform_id_sent": "Identificativo della piattaforma inviato",
    "rt_update_seen": "session.updated ricevuto",
    "rt_first_audio_ms": "Primo audio (ms)",
    "rt_item_delete": "Cancellazione dell'elemento",
    "rt_charged": "Token addebitati",
    "rt_failure": "Errore",
    "rt_server_error_code": "Codice dell'errore del server",
    "rt_server_error_about": "Evento a cui si riferisce l'errore",
    "rt_protocol": "Protocollo",
    "rt_setup_ms": "Configurazione (ms)",
    "rt_close_code": "Codice di chiusura del server",
    "rt_close_1008": "1008: rifiutata dal server (può essere temporaneo: ripeti il controllo)",
    "rt_tools_sent": "Strumenti nella configurazione",
    "rt_usage_reported": "Token comunicati in seguito dal server",
    "route_session": "Sessione in corso",
    "rt_s_state": "Stato",
    "rt_s_reason": "Motivo",
    "rt_s_idle_closes": "Chiusure del server per inattività",
    "rt_s_go_aways": "Avvisi di fine sessione del server (goAway)",
    "rt_s_usage_reports": "Conteggi di token arrivati dopo",
    "rt_s_items_delete_emulated": "Cancellazioni di elementi emulate dal client",
    "rt_s_wire_session": "Conteggi del codec, questa sessione",
    "rt_s_wire_total": "Conteggi del codec, tutte le sessioni",
    "status_pass": "ok",
    "status_fail": "errore",
    "status_skip": "saltato",
    "enroll_intro": (
        "Chiedi alla persona di guardare il robot. Qui non vengono mostrate né salvate immagini."
    ),
    "enroll_start": "Avvia registrazione",
    "enroll_cancel": "Annulla",
    "enroll_complete": "Salva registrazione",
    "frames": "Fotogrammi raccolti",
    "state": "Stato",
    "state_idle": "In attesa",
    "state_collecting": "Raccolta in corso",
    "state_ready": "Pronto per il consenso",
    "state_completed": "Completata",
    "state_cancelled": "Annullata",
    "state_timed_out": "Tempo scaduto",
    "state_completing": "Salvataggio",
    "state_unavailable": "La visione non è attiva",
    "hint_no_face": "Nessun volto inquadrato",
    "hint_too_far": "Avvicinati",
    "hint_too_close": "Allontanati un po'",
    "hint_too_dark": "Troppo buio",
    "hint_multiple_faces": "Una persona alla volta",
    "hint_look_at_robot": "Guarda il robot",
    "hint_hold_still": "Resta fermo",
    "hint_turn_head": "Gira leggermente la testa a sinistra e a destra",
    "display_name": "Nome da mostrare",
    "consent_who": "Nome di chi dà il consenso",
    "scope_title": "Il consenso copre",
    "scope_face": "Riconoscimento del volto",
    "scope_voice": "Riconoscimento di chi parla (voce)",
    "scope_refresh": "Aggiunta di nuovi campioni nel tempo",
    "agree": "Chi dà il consenso ha letto il testo sopra ed è d'accordo.",
    "consent_title": "Consenso",
    "consent_biometric": (
        "Il robot conserva i vettori del volto (e, se scelto, della voce) di questa persona per "
        "riconoscerla. Sono dati biometrici, categoria particolare ai sensi dell'art. 9 GDPR. "
        "Le immagini della camera vengono scartate dopo la registrazione. La persona può "
        "chiedere in ogni momento di vedere o cancellare i propri dati."
    ),
    "consent_cloud_names": (
        "Nomi, preferenze e testo delle conversazioni possono essere inviati al fornitore cloud "
        "del modello linguistico usato dal robot, che li tratta come dati personali. Su queste "
        "rotte il robot invia i nomi reali."
    ),
    "consent_cloud_pseudonyms": (
        "Nomi, preferenze e testo delle conversazioni possono essere inviati al fornitore cloud "
        "del modello linguistico usato dal robot, che li tratta come dati personali. Su queste "
        "rotte il robot sostituisce i nomi presenti nella sua anagrafica con alias neutri. Le "
        "rotte su questa macchina o sulla rete di casa ricevono i nomi reali, quindi un gateway "
        "in rete che inoltra a un fornitore cloud deve essere segnato come cloud "
        "dall'amministratore. Una voce cloud ascolta comunque i nomi che pronuncia. Un "
        "soprannome, un nome storpiato o altri dati personali detti a voce non vengono "
        "sostituiti, né un nome dell'anagrafica che il robot non può sostituire (senza lettere, "
        'una parola del modello di alias o una parola strutturale come "user"): viene '
        "inviato così com'è."
    ),
    "registry_title": "Anagrafica",
    "registry_empty": "Ancora nulla di registrato.",
    "kind_person": "Persona",
    "kind_animal": "Animale",
    "kind_object": "Oggetto",
    "status_pending": "in sospeso",
    "status_active": "attivo",
    "last_seen": "Visto l'ultima volta",
    "never": "mai",
    "rename": "Rinomina",
    "merge": "Unisci in...",
    "merge_pick": "Unisci in questo",
    "forget": "Dimentica (cancella tutto)",
    "delete": "Elimina",
    "confirm_forget": "Cancellare tutti i dati di {name}? Non si può annullare.",
    "confirm_delete": "Eliminare {name}? Non si può annullare.",
    "confirm_purge": "Eliminare questo elemento illeggibile? Non si può annullare.",
    "quarantined_title": "Elementi illeggibili",
    "quarantined_none": "Nessuno.",
    "purge": "Elimina",
    "new_name": "Nuovo nome",
    "catalogue_intro": (
        "Importa i file XMP scritti dal tuo programma di foto. Persone, animali e "
        "oggetti diventano record in attesa; le persone restano solo un nome finché "
        "non fanno la registrazione. La foto è facoltativa, viene letta in memoria e "
        "non viene mai salvata."
    ),
    "catalogue_xmp": "File XMP (.xmp)",
    "catalogue_photo": "La sua foto (JPEG o PNG, facoltativa)",
    "catalogue_import": "Importa",
    "catalogue_pending": "Da rivedere: record in attesa e automatici",
    "catalogue_none": "Niente da rivedere.",
    "catalogue_live": "Visti adesso",
    "catalogue_live_none": "Il robot non vede animali o oggetti in questo momento.",
    "catalogue_pick": "Scegli ciò che il robot vede per confermare un record.",
    "catalogue_confirm": "Questo è {name}",
    "catalogue_activate": "Attiva dalla foto",
    "catalogue_report": "{created}, {existing}.",
    "catalogue_created": "{n} creati",
    "catalogue_created_one": "{n} creato",
    "catalogue_known": "{n} già noti",
    "catalogue_known_one": "{n} già noto",
    "catalogue_conflicts": "Etichette da correggere",
    "catalogue_truncated": "Il file superava il limite; il resto è stato ignorato.",
    "catalogue_clear": "Dimentica gli avvistamenti raccolti",
    "catalogue_clear_confirm": (
        "Dimenticare ciò che il robot ha raccolto su animali e oggetti che non conosce ancora?"
    ),
    "catalogue_cleared": "Dimenticati: {n}.",
    "catalogue_cleared_one": "Dimenticato: {n}.",
    "tombstones_clear": "Permetti il ritorno dei record eliminati ({n})",
    "tombstones_clear_confirm": (
        "Un nuovo import creerà di nuovo i record in attesa che hai eliminato. Continuare?"
    ),
    "tombstones_cleared": "Rimossi: {n}.",
    "tombstones_cleared_one": "Rimosso: {n}.",
    "catalogue_read_failed": "Impossibile leggere il file.",
    "photo_used": "Foto usata.",
    "photo_no_embedder": "Foto saltata: il riconoscimento di oggetti non è attivo.",
    "photo_dims_mismatch": "Foto saltata: la sua forma non corrisponde al file XMP.",
    "origin_auto": "automatico",
    "origin_xmp": "da catalogo",
    "origin_enrolled": "registrato",
    "has_appearance": "con aspetto",
    "no_appearance": "senza aspetto",
    "conflict_category_conflict": "due categorie diverse",
    "conflict_unknown_category": "categoria non riconosciuta",
    "err_xmp_required": "Scegli un file XMP.",
    "err_xmp_too_large": "Il file XMP è troppo grande.",
    "err_xmp_not_xml": "Il file non è un XMP valido.",
    "err_xmp_forbidden_xml": "Il file usa funzioni XML non accettate.",
    "err_image_format": "Sono accettate solo foto JPEG e PNG.",
    "err_image_corrupt": "Impossibile leggere la foto.",
    "err_image_too_large": "La foto è troppo grande.",
    "err_image_too_many_pixels": "La foto ha troppi pixel.",
    "err_image_unsupported": "Su questo robot non si possono leggere le foto.",
    "err_not_pending": "Questo record è già attivo.",
    "err_entry_gone": "Il robot non lo vede più. Sceglilo di nuovo.",
    "err_no_appearance": "Non c'è ancora un aspetto da usare. Scegli qualcosa che il robot vede.",
    "err_kind_mismatch": "Non è lo stesso tipo di cosa.",
    "err_category_mismatch": "Non è la stessa categoria.",
    "err_catalogue_unavailable": "Il catalogo non è disponibile.",
    "err_import_busy": "Un altro import è in corso. Riprova tra un momento.",
    "err_pending_invalid": "Quel nome importato non è più disponibile.",
    "photo_no_regions": "Foto non usata: il file XMP non ha regioni di animali o oggetti.",
    "photo_partial": (
        "Foto usata in parte: il tempo è finito. Importa di nuovo gli stessi file per finire."
    ),
    "pending_link": "Collega a un nome importato",
    "pending_none": "Nessuno: è una persona nuova",
    "debug_title": "Rapporto diagnostico",
    "debug_refresh": "Aggiorna",
    "saved": "Salvato.",
    "err_generic": "Qualcosa è andato storto.",
    "err_unauthorized": "Accedi per continuare.",
    "err_csrf": "Controllo di sessione fallito, ricarica la pagina.",
    "err_bad_pin": "PIN errato.",
    "err_setting_not_allowed": "Questa impostazione non si può modificare dalla web UI.",
    "err_setting_guardrail": "Modifica rifiutata: allenterebbe una regola di sicurezza o privacy.",
    "err_setting_invalid": "Il valore non è valido per questa impostazione.",
    "err_settings_unavailable": "Le impostazioni non sono disponibili.",
    "err_batch_empty": "Non c'è nulla da salvare.",
    "err_batch_too_long": "Troppe impostazioni in un solo salvataggio.",
    "err_batch_duplicate": "La stessa impostazione compare due volte in un salvataggio.",
    "err_batch_endpoint_move": (
        "Non è stato salvato nulla: una modifica sposta una route con chiave API a un altro "
        "indirizzo. Salva quell'indirizzo da solo."
    ),
    "err_batch_loosens_safety": (
        "Non è stato salvato nulla: una modifica allenta un limite di sicurezza. Salva quella "
        "impostazione da sola."
    ),
    "err_value_type": "Il valore ha il tipo sbagliato.",
    "err_value_range": "Il valore è fuori dall'intervallo ammesso.",
    "err_value_choice": "Il valore non è tra quelli ammessi.",
    "err_text_invalid": "Il testo contiene caratteri non ammessi.",
    "err_persist_failed": "Impossibile scrivere il file di configurazione; non è cambiato nulla.",
    "err_value_merged": "Qui le voci si possono aggiungere o modificare, non rimuovere.",
    "err_text_too_long": "Il testo è troppo lungo.",
    "err_key_invalid": "Il nome può usare solo lettere, cifre, trattino e trattino basso.",
    "err_entry_exists": "Esiste già una voce con questo nome.",
    "err_entry_invalid": ("La voce ha un campo che non si può impostare dalla web UI."),
    "err_entry_in_lower_layer": (
        "Questa voce viene dal file di configurazione e non si può rimuovere da qui."
    ),
    "err_entry_not_removed": "Non è stato possibile rimuovere la voce; non è cambiato nulla.",
    "err_endpoint_ack_required": (
        "Questa route ha una chiave API. Salvando, la chiave viene inviata a {host}. Inserisci il "
        "PIN e premi di nuovo il pulsante per consentirlo."
    ),
    "err_url_local_refused": (
        "Da questa pagina una route non può puntare a questo robot né a un indirizzo "
        "link-local. Scrivi una route così nella configurazione dell'app."
    ),
    "err_url_query": "L'indirizzo di una route non può contenere una query (?) o un frammento (#).",
    "err_url_credentials": (
        "L'indirizzo non deve contenere utente, password, token o riferimenti ${secret:...}. "
        "Salva la chiave con `roboemot secrets set NOME` e usa ${secret:NOME} come api_key."
    ),
    "err_language_unsupported": "Per questa lingua non ci sono modelli vocali nell'app.",
    "err_not_resettable": (
        "Questo campo appartiene a una voce aggiunta qui e non si può ripristinare da solo."
    ),
    "err_list_empty": "La lista richiede almeno una voce.",
    "err_list_too_long": "La lista ha troppe voci.",
    "err_phrase_too_long": "Una voce è troppo lunga.",
    "err_phrase_invalid": "Una voce contiene caratteri non ammessi.",
    "err_locked": (
        "Troppi tentativi. Riprova più tardi, oppure riavvia l'app o esegui set-pin sul robot."
    ),
    "err_pin_digits": "Il PIN deve contenere solo cifre.",
    "err_pin_too_short": "Il PIN è troppo corto.",
    "err_pin_not_set": "Nessun PIN ancora impostato.",
    "err_name_required": "Il nome è obbligatorio.",
    "err_name_invalid": "Il nome contiene caratteri non ammessi.",
    "err_name_too_long": "Il nome è troppo lungo.",
    "err_consent_not_agreed": "Il consenso va confermato.",
    "err_scope_invalid": "Scegli almeno un ambito di consenso.",
    "err_id_invalid": "Identificativo non valido.",
    "err_unknown_field": "Campo inatteso.",
    "err_confirm_required": "Serve la conferma.",
    "err_not_found": "Non trovato.",
    "err_wrong_kind": "Non possibile per questo tipo di elemento.",
    "err_consent_refused": "L'anagrafica ha rifiutato il consenso.",
    "err_enrollment_not_ready": "La registrazione non è pronta per essere salvata.",
    "err_forget_incomplete": "Cancellazione incompleta. Riprova.",
    "err_not_implemented": "Non ancora disponibile.",
    "err_body_too_large": "Richiesta troppo grande.",
    "err_bad_request": "Richiesta non valida.",
    "err_origin": "Origine della richiesta rifiutata.",
    "err_vector_leak": "Risposta bloccata.",
    "err_unreachable": "Impossibile raggiungere il robot.",
    "affect_label_calm": "calma",
    "affect_label_joy": "gioia",
    "affect_label_curiosity": "curiosità",
    "affect_label_surprise": "sorpresa",
    "affect_label_sadness": "tristezza",
    "affect_label_fear": "paura",
    "affect_label_annoyance": "fastidio",
    "affect_label_sleepy": "sonnolenza",
    "live_reflex_name_startle_loud": "sussulto per un rumore forte",
    "live_reflex_name_withdraw_close": "ritrarsi da qualcosa di troppo vicino",
    "live_reflex_name_turn_to_voice": "girarsi verso una voce",
    "live_reflex_name_startle_lift": "sussulto quando sollevato",
    "live_code_off": "spenta",
    "live_code_didnt_catch": "non ha capito",
    "live_code_failed_action": "una stazione radio si è interrotta",
    "live_code_shown_object": "una cosa mostrata",
    "live_code_returning_person": "una persona è tornata",
    "live_code_blocked": "bloccata",
    "live_code_connecting": "in connessione",
    "live_code_connected": "connessa",
    "live_code_closed": "chiusa",
    "live_code_fallback_local": "in uso la voce locale",
    "live_code_no_route": "nessuna route",
    "live_code_no_opt_in": "audio verso il cloud non consentito",
    "live_code_no_extra": "extra realtime non installato",
    "live_code_provider": "nessun fornitore di sessione",
    "live_code_pseudonyms": "i nomi non si possono pseudonimizzare per questo host",
    "live_code_budget": "budget di token esaurito",
    "live_code_unavailable": "non disponibile",
    "live_code_conversation_end": "conversazione finita",
    "live_code_asleep": "il robot dorme",
    "live_code_shutdown": "in spegnimento",
    "live_code_reconfigured": "impostazioni cambiate",
    "live_code_expired": "scaduta",
    "live_code_input_reset": "ingresso audio azzerato",
    "live_code_pending_calls": "una chiamata a uno strumento rimasta aperta",
    "live_code_closed_by_server": "chiusa dal server",
    "live_code_go_away": "il server ha chiuso la sessione",
    "live_code_idle_close": "inattiva, chiusa dal server",
    "live_code_server_refused": "rifiutata di nuovo dal server (chiave, quota o accesso)",
    "live_code_setup_unready": "la configurazione della sessione non era pronta",
    "live_code_connect_failed": "connessione fallita",
    "live_code_connect_timeout": "connessione scaduta",
    "live_code_connection_lost": "connessione persa",
    "live_code_key_unavailable": "chiave non disponibile",
    "live_code_oversize": "messaggio troppo grande",
    "live_code_receive_failed": "ricezione fallita",
    "live_code_send_failed": "invio fallito",
    "live_code_send_stuck": "invio bloccato",
    "live_code_stall": "la risposta si è fermata",
    "live_code_service_too_old": "il servizio voce è troppo vecchio per questo robot",
    "live_code_character": (
        "le regole di sicurezza del robot sono troppo lunghe per il servizio voce (o la sua "
        "persona è vuota): non è stato inviato nulla"
    ),
    "live_code_character_changed": "il carattere del robot è cambiato",
    "live_code_certificate_refused": (
        "il certificato del servizio voce è cambiato o non è fidato: non è stato inviato nulla"
    ),
    "live_code_no_session": "nessuna sessione",
    "live_code_timeout": "tempo scaduto",
    "live_code_connection": "errore di connessione",
    "live_code_os_error": "errore di sistema",
    "live_code_runtime_error": "errore in esecuzione",
    "live_code_value_error": "valore non valido",
    "live_code_key_error": "chiave mancante",
    "live_code_type_error": "tipo sbagliato",
    "live_code_cancelled": "annullato",
    "live_code_vad": "rilevatore di voce",
    "live_code_onset": "inizio del suono",
    "live_code_keyword": "parola chiave",
    "live_code_quiet": "silenzio",
    "live_code_speech_end": "fine del parlato",
    "live_code_refused": "rifiutata",
    "live_code_url_key_host": "chiave non inviata a questo host",
    "live_code_other": "altro",
    "check_reason_chunks": "blocchi: {chunks}",
    "check_reason_chunks_cut": "blocchi: {chunks}, troncato a max_tokens {max_tokens}",
    "check_reason_no_stream": "nessun testo in streaming",
    "check_reason_stream_broke": "streaming interrotto; blocchi ricevuti: {chunks}",
    "check_reason_no_text_stream": "nessun testo nello streaming",
    "check_reason_single_chunk": "il testo è arrivato in un solo blocco",
    "check_reason_out_of_tokens": "token finiti prima di rispondere (max_tokens {max_tokens})",
    "check_reason_no_content_within": "nessun contenuto entro {limit} s",
    "check_reason_no_answer": "nessuna risposta da misurare",
    "check_reason_latency": (
        "{seconds} s su {limit} s ammessi (un solo campione a freddo, connessione TLS inclusa)"
    ),
    "check_reason_no_reply": "nessuna risposta da valutare",
    "check_reason_too_short": "risposta troppo corta per valutarla (parole: {count})",
    "check_reason_italian_ratio": "{ratio}% di parole funzionali italiane, ne servono {need}%",
    "check_reason_unreachable": "route non raggiungibile",
    "check_reason_budget_spent": "budget giornaliero di token esaurito dalla richiesta precedente",
    "check_reason_tool_failed": "richiesta con strumento fallita",
    "check_reason_no_tool_call": "nessuna chiamata a strumento nella risposta",
    "check_reason_unknown_tool": "la chiamata nomina uno strumento sconosciuto",
    "check_reason_bad_arguments": (
        "gli argomenti della chiamata non sono un oggetto JSON entro i limiti"
    ),
    "check_reason_no_call_id": "la chiamata a strumento non ha un id",
    "check_reason_budget_before_answer": (
        "budget giornaliero di token esaurito prima della risposta"
    ),
    "check_reason_tool_result_rejected": "risultato dello strumento rifiutato",
    "check_reason_no_text_after": "nessuna risposta di testo dopo il risultato dello strumento",
    "check_reason_round_trip_ok": "chiamata, risultato e risposta",
    "check_reason_connected": "sessione pronta",
    "check_reason_session_failed": "sessione fallita: {failure}",
    "check_reason_first_audio": "{ms} ms",
    "check_reason_no_audio": "nessun audio",
    "check_reason_item_create_refused": "creazione dell'elemento rifiutata",
    "check_reason_item_delete_accepted": "accettata",
    "check_reason_item_delete_refused": "rifiutata",
    "check_reason_item_delete_unconfirmed": "non confermata",
    "check_reason_item_delete_emulated": "emulata dal client: il server non ha la cancellazione",
    "check_reason_no_tools": "nessuno strumento: il robot non può ignorare né agire",
    "check_reason_tool_rounds_exceeded": "chiamate di strumenti ancora aperte dopo {rounds} giri",
    "check_why_http": "{detail}",
    "check_why_timeout": "tempo scaduto",
    "check_why_unreachable": "route non raggiungibile",
    "check_why_error": "errore {detail}",
    "check_withheld": "messaggio del server nascosto: citava la richiesta",
    "check_reasoned": "il modello ha ragionato per {n} caratteri prima di rispondere",
    "check_reasoned_one": "il modello ha ragionato per {n} carattere prima di rispondere",
    "rt_mode_direct": "diretta",
    "rt_mode_platform": "piattaforma",
    "rt_header_sent": "inviata",
    "rt_header_refused": "rifiutata",
    "rt_header_not_sent": "non inviata",
    "rt_header_none": "la route non ha chiave",
    "rt_item_not_run": "non eseguita",
    "rt_item_accepted": "accettata",
    "rt_item_refused": "rifiutata",
    "rt_item_unconfirmed": "non confermata",
    "rt_item_emulated": "emulata (nessuna conferma del server)",
    "category_bird": "uccello",
    "category_cat": "gatto",
    "category_dog": "cane",
    "category_horse": "cavallo",
    "category_sheep": "pecora",
    "category_cow": "mucca",
    "category_cup": "tazza",
    "category_bottle": "bottiglia",
    "category_chair": "sedia",
    "category_couch": "divano",
    "category_tv": "televisore",
    "category_laptop": "portatile",
    "category_book": "libro",
    "category_remote": "telecomando",
    "category_bowl": "ciotola",
    "category_potted_plant": "pianta",
    "category_cell_phone": "telefono",
    "category_teddy_bear": "orsacchiotto",
    "tab_emotions": "Emozioni",
    "emo_intro": (
        "Come si sente il robot adesso e perché, con due prove. La scheda si aggiorna mentre è "
        "aperta e visibile; non mostra persone, immagini o suoni."
    ),
    "emo_disabled_title": "La scheda Emozioni è spenta",
    "emo_disabled_body": (
        "Per accenderla apri Impostazioni, cerca webui.emotions.enabled e attivala. Vale subito, "
        "senza riavvio."
    ),
    "emo_affect": "Stato affettivo",
    "emo_baseline": "Punto di riposo: valenza {v}, attivazione {a}",
    "emo_register": "Registro",
    "emo_register_intro": "Come si comporta il robot con le persone in vista, dopo la personalità.",
    "emo_register_none": "Ancora nessun registro.",
    "emo_people": "Persone a cui si applica",
    "emo_persona": "Personalità",
    "emo_persona_intro": "Cosa cambia la personalità nei movimenti e nella voce.",
    "emo_circadian": "Ritmo giornaliero",
    "emo_sleepiness": "Sonnolenza",
    "emo_circ_amplitude": "Ampiezza dei movimenti",
    "emo_expression": "Ultima espressione",
    "emo_expression_none": "Ancora nessuna espressione.",
    "emo_expression_line": "{label}, ampiezza {amp}; {n} eseguite dall'avvio",
    "emo_expression_line_one": "{label}, ampiezza {amp}; {n} eseguita dall'avvio",
    "emo_moved": "Cosa ha mosso lo stato affettivo",
    "emo_moved_none": "Ancora niente.",
    "emo_moved_note": (
        "Dal più recente, in memoria finché la scheda è accesa. Gli eventi sono nomi della "
        "configurazione."
    ),
    "emo_ago": "{n} s fa",
    "emo_rule": "regola n. {n}",
    "emo_llm": "la conversazione",
    "emo_no_label": "nessuna etichetta",
    "emo_delta": "valenza {dv}, attivazione {da}",
    "emo_controls": "Prova",
    "emo_controls_intro": (
        "Ogni prova chiede il PIN. Il robot si muove come farebbe da solo: stesso registro, "
        "personalità, ritmo giornaliero e limiti di sicurezza."
    ),
    "emo_play": "Esegui",
    "emo_play_label": "Espressione o gesto",
    "emo_play_hint": (
        "Parte al prossimo ciclo del comportamento, come quando la chiede la conversazione."
    ),
    "emo_group_labels": "Espressioni",
    "emo_group_gestures": "Gesti",
    "emo_play_message": "Eseguire {name} sul robot? Si muove entro i suoi limiti di sicurezza.",
    "emo_play_queued": "{name} partirà tra un momento.",
    "emo_play_not_queued": (
        "{name} non è stato eseguito: troppo presto dopo l'ultimo, oppure il robot riposa."
    ),
    "emo_inject": "Attiva la regola",
    "emo_inject_label": "Regola di valutazione",
    "emo_inject_hint": (
        "Agisce come se l'evento della regola fosse accaduto. Parte la sua pausa, quindi per un "
        "po' l'evento reale viene ignorato."
    ),
    "emo_rule_option": "n. {n} {event} → {label}",
    "emo_inject_message": "Attivare la regola n. {n} come se il suo evento fosse accaduto?",
    "emo_inject_fired": "Regola n. {n} attivata.",
    "emo_inject_cooldown": "La regola n. {n} non si è attivata: è nella sua pausa.",
    "gesture_nod": "annuire",
    "gesture_shake": "scuotere la testa",
    "gesture_puzzled": "perplesso",
    "gesture_perk_up": "drizzarsi",
    "err_emotions_disabled": "La scheda Emozioni è spenta.",
    "err_emotions_unavailable": "La scheda Emozioni non è disponibile su questo robot.",
    "err_robot_asleep": "Il robot dorme: le prove sono sospese.",
    "err_motors_off": "I motori sono spenti: le prove sono sospese.",
    "err_external_control": "Qualcuno o qualcosa sta muovendo il robot: le prove sono sospese.",
    "err_unknown_expression": "Questo robot non ha questa espressione o questo gesto.",
    "err_unknown_rule": "Regola di valutazione inesistente.",
    "tab_tools": "Strumenti",
    "settings_purpose_tools": "Strumenti vocali",
    "tools_intro": (
        "Gli strumenti vocali del robot: cosa è impostato, cosa è stato perso e cosa suona, con "
        "l'interruttore e le impostazioni di ogni strumento. Ogni modifica chiede il PIN."
    ),
    "tools_name_sleep": "Sonno",
    "tools_name_scheduler": "Timer e promemoria",
    "tools_name_weather": "Meteo",
    "tools_name_radio": "Radio",
    "tools_about_sleep": "Se glielo chiedi, il robot fa un pisolino; il suo nome lo sveglia.",
    "tools_about_scheduler": (
        "Timer e promemoria impostati a voce; il robot li annuncia alla scadenza."
    ),
    "tools_about_weather": (
        "Le previsioni di Open-Meteo per il luogo qui sotto. Acceso, il luogo va a Open-Meteo."
    ),
    "tools_about_radio": (
        "Radio via internet dall'elenco delle stazioni. Acceso, il robot si collega all'indirizzo "
        "della stazione."
    ),
    "tools_switch_label": "Acceso",
    "tools_switch_title": "{tool}: interruttore",
    "tools_switch_on": "Accendi",
    "tools_switch_off": "Spegni",
    "tools_opt_in": (
        "Consenso dell'amministratore (SPEC 12): {paths}. Acceso, il robot si collega a un "
        "servizio internet quando glielo chiedi."
    ),
    "tools_opt_out": (
        "Consenso dell'amministratore revocato (SPEC 12): {paths}. Il robot non si collega più a "
        "quel servizio."
    ),
    "tools_status_ready": "Pronto",
    "tools_status_off": "Spento",
    "tools_status_unavailable": "Non disponibile",
    "tools_unavailable_sleep": "Il ritmo giornaliero non è attivo.",
    "tools_unavailable_scheduler": "I timer richiedono l'ascolto vocale, che non è attivo.",
    "tools_unavailable_weather": "Prima imposta un luogo.",
    "tools_unavailable_radio": (
        "Aggiungi una stazione, oppure l'altoparlante di questo robot non può suonare musica."
    ),
    "tools_settings": "Impostazioni",
    "tools_settings_unavailable": (
        "Le impostazioni non si possono leggere ora; è mostrato solo lo stato."
    ),
    "tools_items": "Timer e promemoria",
    "tools_items_none": "Nessun timer o promemoria impostato.",
    "tools_items_off": "Timer e promemoria sono spenti.",
    "tools_items_unavailable": "Timer e promemoria non sono disponibili in questa esecuzione.",
    "tools_kind_timer": "Timer",
    "tools_kind_reminder": "Promemoria",
    "tools_no_label": "senza etichetta",
    "tools_repeat_once": "una volta",
    "tools_repeat_daily": "ogni giorno",
    "tools_repeat_weekdays": "nei giorni feriali",
    "tools_repeat_days": "di {days}",
    "tools_weekday_1": "lunedì",
    "tools_weekday_2": "martedì",
    "tools_weekday_3": "mercoledì",
    "tools_weekday_4": "giovedì",
    "tools_weekday_5": "venerdì",
    "tools_weekday_6": "sabato",
    "tools_weekday_7": "domenica",
    "tools_cancel": "Annulla",
    "tools_cancel_message": "Annullare “{what}”? Non sarà annunciato.",
    "tools_cancelled": "Annullato.",
    "tools_missed": "Persi",
    "tools_missed_intro": (
        "Sono scaduti mentre RoboEmot non era in esecuzione e non sono stati annunciati."
    ),
    "tools_missed_none": "Nulla è stato perso.",
    "tools_missed_clear": "Svuota l'elenco",
    "tools_missed_clear_message": "Svuotare l'elenco dei timer e promemoria persi?",
    "tools_missed_cleared": "L'elenco dei persi è vuoto.",
    "tools_playing": "In riproduzione",
    "tools_playing_none": "Non suona nulla.",
    "tools_playing_line": "{name}, volume della musica {volume} dB",
    "tools_radio_stop": "Ferma",
    "tools_radio_stop_message": "Fermare la radio?",
    "tools_radio_stopped": "La radio si è fermata.",
    "tools_radio_test_ok": "{name} suona.",
    "tools_radio_test_unreachable": "{name} non è raggiungibile.",
    "tools_radio_test_disabled": "{name} non può suonare ora: il robot dorme.",
    "tools_place_title": "Luogo",
    "tools_place": "Luogo: {place}",
    "tools_place_unnamed": "impostato, senza nome",
    "tools_place_none": "Nessun luogo impostato: il meteo resta spento.",
    "tools_place_hidden": "Un luogo è impostato; il suo nome è privato.",
    "tools_place_search_label": "Cerca un luogo",
    "tools_place_search_hint": (
        "La ricerca va alla ricerca luoghi di Open-Meteo; il nome che scrivi non viene salvato."
    ),
    "tools_place_search": "Cerca",
    "tools_place_search_message": "Cerca questo luogo su Open-Meteo.",
    "tools_place_results_none": "Nessun luogo corrisponde.",
    "tools_place_use": "Usa",
    "tools_place_use_message": "Imposta il luogo su {place} (circadian.location e il suo nome).",
    "tools_stations": "Stazioni",
    "tools_stations_intro": (
        "Il robot suona solo questi indirizzi; il modello sceglie una stazione per nome o genere."
    ),
    "tools_stations_none": "Ancora nessuna stazione.",
    "tools_station_test": "Prova",
    "tools_station_test_message": "Suonare {name} adesso?",
    "tools_station_remove": "Rimuovi",
    "tools_station_remove_message": "Rimuovere la stazione {name}?",
    "tools_station_removed": "{name} è stata rimossa.",
    "tools_station_lower": "Questa stazione è in un file di configurazione; rimuovila lì.",
    "tools_station_new": "Nuova stazione",
    "tools_station_name": "Nome",
    "tools_station_url": "Indirizzo dello stream",
    "tools_station_url_hint": "http o https, senza nome utente, virgolette o spazi.",
    "tools_station_genres": "Generi",
    "tools_station_genres_hint": "Separati da virgole, per esempio jazz, notizie.",
    "tools_station_language": "Lingua (facoltativa)",
    "tools_station_needs": "Una stazione ha bisogno di un nome e di un indirizzo.",
    "tools_station_add": "Aggiungi",
    "tools_station_add_message": "Aggiungi la stazione {name}.",
    "tools_station_added": "{name} è stata aggiunta.",
    "err_radio_catalogue_unavailable": (
        "Il catalogo delle stazioni non si legge; guarda il log del robot."
    ),
    "tools_catalogue": "Catalogo delle stazioni",
    "tools_catalogue_intro": (
        "Stream verificati che arrivano con RoboEmot, divisi per genere. Non suona nulla finché "
        "non aggiungi una stazione; una stazione aggiunta è una stazione normale, che puoi "
        "modificare o rimuovere."
    ),
    "tools_catalogue_group_jazz": "Jazz",
    "tools_catalogue_group_ambient_chillout": "Ambient, chillout",
    "tools_catalogue_group_funk_soul_rnb": "Funk, soul, R&B",
    "tools_catalogue_group_hiphop_rap": "Hip-hop, rap",
    "tools_catalogue_group_rock": "Rock",
    "tools_catalogue_group_metal_progressive": "Metal, progressive",
    "tools_catalogue_add_all": "Aggiungi tutte",
    "tools_catalogue_add_all_message": "Aggiungi {n} stazioni di {group}.",
    "tools_catalogue_add_all_message_one": "Aggiungi {n} stazione di {group}.",
    "tools_catalogue_added": "Aggiunta",
    "tools_catalogue_all_added": "Tutte le stazioni di {group} sono già nell'elenco.",
    "tools_catalogue_added_n": "{n} stazioni aggiunte.",
    "tools_catalogue_added_n_one": "{n} stazione aggiunta.",
    "tools_catalogue_skipped_n": "{n} già nell'elenco.",
    "tools_catalogue_failed_n": "{n} non aggiunte.",
    "tools_catalogue_failed_n_one": "{n} non aggiunta.",
    "tools_catalogue_stopped": "Interrotto: {reason} {n} stazioni non provate.",
    "tools_catalogue_stopped_one": "Interrotto: {reason} {n} stazione non provata.",
    "tools_catalogue_unofficial": (
        "Stream non ufficiale: chi lo gestisce non pubblica un permesso per lettori come questo."
    ),
    "tools_catalogue_policy": "{operator}: condizioni dello streaming",
    "err_tools_unavailable": "La scheda Strumenti non è disponibile su questo robot.",
    "err_scheduler_unavailable": "Timer e promemoria non sono disponibili in questa esecuzione.",
    "err_radio_unavailable": "L'altoparlante di questo robot non può suonare la radio.",
    "err_radio_disabled": "La radio è spenta: prima accendila.",
    "err_skill_packs_unavailable": (
        "Le abilità non sono disponibili: prima accendi la voce del robot."
    ),
    "err_unknown_pack": "Questa abilità non è installata.",
    "err_llm_skills_missing": (
        "Le abilità richiedono gli strumenti skill_pack_start e skill_pack_end in "
        "conversation.llm_skills."
    ),
    "err_max_enabled": "Troppe abilità accese: prima spegnine una.",
    "err_too_large_for_route": "Questa abilità è troppo grande per la route {route}.",
    "err_exists": "Un'abilità con questo nome è già installata: scegli Sostituisci.",
    "err_invalid": "Il file dell'abilità non è valido.",
    "err_bad_upload": "Non è stato possibile leggere il caricamento.",
    "err_too_large": "Il caricamento è troppo grande.",
    "err_too_many_files": "L'archivio contiene troppi file.",
    "err_bad_path": "L'archivio contiene un percorso fuori dalla sua cartella.",
    "err_link": "L'archivio contiene un collegamento, che non è permesso.",
    "err_not_zip": "Carica un file SKILL.md o un archivio .zip.",
    "err_no_skill_md": "Il caricamento non contiene un file SKILL.md.",
    "err_bad_zip": "L'archivio è danneggiato o usa un formato che non si può leggere.",
    "skills_reason_reserved_text": (
        'Le istruzioni contengono la riga riservata "End of the skill pack text."'
    ),
    "skills_title": "Abilità",
    "skills_intro": (
        "Le abilità sono file di testo (SKILL.md) che insegnano al robot un'attività, per "
        "esempio un quiz. Una nuova abilità resta spenta finché non la accendi dopo averne "
        "letto il testo. Il robot ne avvia una solo quando qualcuno la chiede."
    ),
    "skills_none": "Nessuna abilità installata. Aggiungi un file SKILL.md o un archivio .zip.",
    "skills_tools_missing": (
        "Gli strumenti skill_pack_start e skill_pack_end non sono in conversation.llm_skills, "
        "quindi nessuna abilità può essere usata."
    ),
    "skills_state_on": "Accesa",
    "skills_state_off": "Spenta",
    "skills_state_invalid": "Non valida",
    "skills_state_missing": "Mancante",
    "skills_state_too_large": "Troppo grande",
    "skills_reason_no_skill_md": "La cartella non contiene un file SKILL.md.",
    "skills_reason_not_utf8": "SKILL.md non è testo UTF-8.",
    "skills_reason_no_front_matter": "SKILL.md non inizia con un blocco ---.",
    "skills_reason_bad_name": "Il nome usa caratteri diversi da a-z, 0-9 e trattini.",
    "skills_reason_name_mismatch": "Il nome è diverso dal nome della cartella.",
    "skills_reason_no_description": "Manca la descrizione.",
    "skills_reason_description_too_long": "La descrizione è troppo lunga.",
    "skills_reason_body_empty": "Le istruzioni sono vuote.",
    "skills_reason_body_too_long": "Le istruzioni sono troppo lunghe.",
    "skills_too_large": "Troppo grande per la route {route}: il robot la salta.",
    "skills_ignored": "Non usati, perché RoboEmot non esegue codice dalle abilità: {files}",
    "skills_turn_on": "Accendi",
    "skills_turn_off": "Spegni",
    "skills_remove": "Rimuovi",
    "skills_end": "Termina",
    "skills_active": "Attiva ora: {name}",
    "skills_add": "Aggiungi abilità",
    "skills_rescan": "Rileggi",
    "skills_replace": "Sostituisci",
    "skills_on_message": (
        "Leggi il testo di “{name}”. Una volta accesa, il robot la segue quando qualcuno "
        "chiede questa attività."
    ),
    "skills_on_done": "“{name}” è accesa.",
    "skills_off_message": "Spegnere “{name}”? Se è attiva ora, termina.",
    "skills_remove_message": "Rimuovere “{name}” dal robot? La sua cartella viene eliminata.",
    "skills_end_message": "Terminare ora l'abilità attiva?",
    "skills_rescan_message": "Rileggere le cartelle delle abilità?",
    "skills_add_message": (
        "Aggiungere “{file}”? La nuova abilità resta spenta finché non la accendi."
    ),
    "skills_replace_message": (
        "Un'abilità con il nome contenuto in “{file}” è già installata. Sostituirla? L'abilità "
        "sostituita viene spenta."
    ),
    "skills_added": "Abilità aggiunta. Resta spenta finché non la accendi.",
    "err_unknown_item": "Quel timer o promemoria non c'è più.",
    "err_unknown_station": "Nessuna stazione ha questo nome.",
    "err_geocode_unreachable": "La ricerca luoghi non è raggiungibile.",
    "err_geocode_failed": "La ricerca luoghi ha dato una risposta illeggibile.",
    "err_query_invalid": "Scrivi il nome di un luogo; questo è vuoto o troppo lungo.",
    "err_tools_too_soon": "Aspetta qualche secondo prima di riprovare.",
}

STRINGS: dict[str, dict[str, str]] = {"en": EN, "it": IT}


def language_for(configured: str) -> str:
    """The page language for a ``conversation.language`` value (``it``, ``it-IT``, ...)."""
    short = configured.lower().replace("_", "-").split("-")[0]
    return short if short in STRINGS else DEFAULT_LANGUAGE
