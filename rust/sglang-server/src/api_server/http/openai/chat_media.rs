//! Keep media attached to the text renderer's final prompt order, including
//! reordered tool results. The text-only processor remains usable by routers;
//! only this engine adapter hands image sources to the native MM worker pool.
use crate::message::multimodal::MmItem;
use crate::message::request::MmData;
use serde_json::{Value, json};

pub(super) const DSV41_IMAGE: &str = "<｜deepseek_image｜>";

pub(super) struct ChatImages {
    images: Vec<(String, String)>,
}

impl ChatImages {
    pub(super) fn extract(raw: &mut Value) -> Result<Self, String> {
        let prefix = format!("sglang_image_{}_", uuid::Uuid::new_v4().simple());
        let mut images = Vec::new();
        for message in raw["messages"]
            .as_array_mut()
            .ok_or("messages must be an array")?
        {
            if let Some(parts) = message["content"].as_array_mut() {
                for part in parts {
                    match part["type"].as_str() {
                        Some("text") => {}
                        Some("image_url") => {
                            let source = &part["image_url"];
                            let url = source
                                .as_str()
                                .or_else(|| source["url"].as_str())
                                .filter(|url| !url.is_empty())
                                .ok_or("Image block does not contain a valid source")?;
                            if images.len() == sglang_mm::driver::MAX_ITEMS_PER_REQUEST {
                                return Err("too many image content parts".into());
                            }
                            let marker = format!("{prefix}{}_end", images.len());
                            images.push((marker.clone(), url.to_owned()));
                            *part = json!({"type":"text", "text":marker});
                        }
                        _ => {
                            return Err(
                                "DeepSeek V4.1 supports text and image_url content only".into()
                            );
                        }
                    }
                }
            }
        }
        Ok(Self { images })
    }

    pub(super) fn restore(self, text: &mut String) -> Result<Option<Box<MmData>>, String> {
        let mut ordered = self
            .images
            .into_iter()
            .map(|(marker, source)| {
                let mut positions = text.match_indices(&marker);
                let (position, _) = positions
                    .next()
                    .ok_or("image was dropped from the rendered prompt")?;
                if positions.next().is_some() {
                    return Err("image occurs more than once in the rendered prompt");
                }
                Ok((position, marker, source))
            })
            .collect::<Result<Vec<_>, &str>>()
            .map_err(str::to_owned)?;
        ordered.sort_unstable_by_key(|(position, _, _)| *position);
        for (position, marker, _) in ordered.iter().rev() {
            text.replace_range(*position..*position + marker.len(), DSV41_IMAGE);
        }
        Ok((!ordered.is_empty()).then(|| {
            Box::new(MmData {
                image_data: ordered
                    .into_iter()
                    .map(|(_, _, source)| MmItem::Source(source))
                    .collect(),
                ..Default::default()
            })
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        ChatFormatter,
        chat::prepare_chat,
        test_utils::{app_state, frontend_closed},
    };
    use super::*;
    use std::sync::Arc;

    struct Codepoints;
    impl crate::api_server::http::work::Codec for Codepoints {
        fn encode(&self, text: &str, _: bool) -> Result<Vec<i64>, String> {
            Ok(text.chars().map(|c| c as i64).collect())
        }
        fn decode(&self, _: &[u32], _: bool) -> Result<String, String> {
            unreachable!()
        }
    }

    #[tokio::test]
    async fn python_render_parity_and_native_media_handoff() {
        let mut state = app_state(frontend_closed());
        let state = Arc::get_mut(&mut state).unwrap();
        Arc::make_mut(&mut state.server_args)
            .model_config
            .is_multimodal = true;
        state.chat_formatter = Some(ChatFormatter::DeepSeek(
            sglang_processor::ChatFormatter::DeepSeekV41,
        ));
        state.codec = Some(Arc::new(Codepoints));
        let cases: Vec<Value> =
            serde_json::from_str(include_str!("testdata/dsv41_images.json")).unwrap();
        for case in cases {
            let (requests, _) = match prepare_chat(state, case["request"].clone()) {
                Ok(result) => result,
                Err(response) => panic!(
                    "{}: {:?}",
                    case["name"],
                    axum::body::to_bytes(response.into_body(), 8192)
                        .await
                        .unwrap()
                ),
            };
            assert_eq!(requests.len(), 1);
            let req = &requests[0];
            let expected: Vec<i64> = case["prompt"]
                .as_str()
                .unwrap()
                .chars()
                .map(|c| c as i64)
                .collect();
            assert_eq!(
                req.input_ids.as_ref().unwrap(),
                &expected,
                "{}",
                case["name"]
            );
            let images: Vec<&str> = req
                .mm
                .as_ref()
                .unwrap()
                .image_data
                .iter()
                .map(|i| i.source().unwrap())
                .collect();
            let expected: Vec<&str> = case["images"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| s.as_str().unwrap())
                .collect();
            assert_eq!(images, expected);
        }
        Arc::make_mut(&mut state.server_args)
            .model_config
            .is_multimodal = false;
        assert!(prepare_chat(state, json!({"model":"model", "messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]})).is_err());
    }
    #[test]
    fn media_follows_rendered_tool_order_and_is_not_silently_dropped() {
        let mut raw = json!({"messages":[
            {"role":"tool","content":[{"type":"image_url","image_url":{"url":"second"}}]},
            {"role":"tool","content":[{"type":"image_url","image_url":"first"}]}
        ]});
        let images = ChatImages::extract(&mut raw).unwrap();
        let mut text = format!(
            "{} then {}",
            raw["messages"][1]["content"][0]["text"].as_str().unwrap(),
            raw["messages"][0]["content"][0]["text"].as_str().unwrap()
        );
        let mm = images.restore(&mut text).unwrap().unwrap();
        assert_eq!(
            mm.image_data
                .iter()
                .map(|i| i.source().unwrap())
                .collect::<Vec<_>>(),
            vec!["first", "second"]
        );
        assert_eq!(text, format!("{DSV41_IMAGE} then {DSV41_IMAGE}"));
        let mut raw = json!({"messages":[{"content":[{"type":"image_url","image_url":"x"}]}]});
        assert!(
            ChatImages::extract(&mut raw)
                .unwrap()
                .restore(&mut String::new())
                .is_err()
        );
    }
}
