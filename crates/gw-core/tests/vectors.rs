use gw_core::{
    CanonicalCacheInput, CanonicalCacheInputView, CoreError, MAX_CANONICAL_DEPTH,
    canonical_cache_key, canonical_cache_key_ref, canonical_json, scrub_pii, scrub_pii_cow,
    write_canonical_json,
};
use serde::Deserialize;
use std::borrow::Cow;
use std::collections::HashMap;

#[derive(Debug, Deserialize)]
struct VectorFile {
    vectors: Vec<TestVector>,
}

#[derive(Debug, Deserialize)]
struct TestVector {
    id: String,
    input: CanonicalCacheInput,
    expected_canonical_json: String,
    expected_sha256: String,
}

#[test]
fn canonical_cache_vectors_match_expected_hashes() {
    let raw = include_str!("../../../test-vectors/canonical-cache-vectors.json");
    let parsed: VectorFile = serde_json::from_str(raw).expect("vector JSON should deserialize");
    assert!(
        parsed.vectors.len() >= 7,
        "expected at least 7 test vectors"
    );

    let mut hashes_by_id: HashMap<String, String> = HashMap::new();
    for vec in &parsed.vectors {
        let json = canonical_json(&vec.input)
            .unwrap_or_else(|e| panic!("canonical_json failed for {}: {e}", vec.id));
        assert_eq!(
            json, vec.expected_canonical_json,
            "canonical JSON mismatch for {}",
            vec.id
        );

        let hash = canonical_cache_key(&vec.input)
            .unwrap_or_else(|e| panic!("canonical_cache_key failed for {}: {e}", vec.id));
        assert_eq!(hash, vec.expected_sha256, "SHA-256 mismatch for {}", vec.id);
        assert_eq!(hash.len(), 64);
        assert!(
            hash.chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        );

        hashes_by_id.insert(vec.id.clone(), hash);
    }

    // (b) NFD and NFC Vietnamese diacritics must produce the exact same hash
    assert_eq!(
        hashes_by_id["vietnamese_nfd"],
        hashes_by_id["vietnamese_nfc"]
    );

    // (c) Different tenant_scope or experiment_variant must produce distinct hashes
    assert_ne!(
        hashes_by_id["basic_english"],
        hashes_by_id["tenant_scope_other"]
    );
    assert_ne!(
        hashes_by_id["basic_english"],
        hashes_by_id["experiment_variant_treatment"]
    );
    assert_ne!(
        hashes_by_id["tenant_scope_other"],
        hashes_by_id["experiment_variant_treatment"]
    );

    // (d) Key-order independence in response_format and tools
    assert_eq!(hashes_by_id["key_order_a"], hashes_by_id["key_order_b"]);
}

#[test]
fn canonical_rejects_non_finite_temperature() {
    let input = CanonicalCacheInput {
        route_mode: Some("auto:fastest".into()),
        model_group: Some("auto:fastest".into()),
        tenant_scope: Some("t1".into()),
        temperature: Some(f64::NAN),
        ..Default::default()
    };
    assert!(canonical_cache_key(&input).is_err());
}

#[test]
fn canonical_normalizes_negative_zero_and_sorts_integer_keys_lexicographically() {
    let input_neg_zero = CanonicalCacheInput {
        route_mode: Some("auto:fastest".into()),
        model_group: Some("auto:fastest".into()),
        tenant_scope: Some("tenant-1".into()),
        temperature: Some(-0.0),
        messages: Some(vec![serde_json::json!({
            "role": "user",
            "content": "hi",
            "score": -0.0
        })]),
        response_format: Some(serde_json::json!({
            "10": "ten",
            "2": "two",
            "a": 1
        })),
        ..Default::default()
    };

    let input_pos_zero = CanonicalCacheInput {
        temperature: Some(0.0),
        messages: Some(vec![serde_json::json!({
            "role": "user",
            "content": "hi",
            "score": 0.0
        })]),
        ..input_neg_zero.clone()
    };

    let json_neg = canonical_json(&input_neg_zero).expect("neg zero canonical_json");
    let json_pos = canonical_json(&input_pos_zero).expect("pos zero canonical_json");
    assert_eq!(json_neg, json_pos);
    assert!(json_neg.contains("\"temperature\":0"));
    assert!(json_neg.contains("\"score\":0"));
    assert!(json_neg.contains("\"response_format\":{\"10\":\"ten\",\"2\":\"two\",\"a\":1}"));
    assert_eq!(
        canonical_cache_key(&input_neg_zero).expect("hash neg"),
        canonical_cache_key(&input_pos_zero).expect("hash pos")
    );
}

#[test]
fn scrub_pii_redacts_sensitive_patterns_without_corrupting_vietnamese_text() {
    let raw = concat!(
        "Khách hàng Nguyễn Văn A, email: nguyen.van.a+test@gmail.com, ",
        "SĐT: 0912345678, 091 234 5678, 091-234-5678, +84 91 234 5678, ",
        "+84987654321 và 84351234567, ",
        "CCCD: 079095012345, thẻ: 4111-1111-1111-1111 hoặc 4111111111111111. ",
        "Keys: gw_live_0123456789abcdef0123456789abcdef, ",
        "sk-proj_AbCdEf1234567890, gsk_liveKey1234567890, ",
        "AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz0123456, ",
        "AQ.FakeTestKey0123456789_abcdef-ghij, ",
        "nvapi-AbCdEf1234567890abcd, hf_AbCdEf1234567890abcd, ",
        "Header: Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig."
    );

    let scrubbed = scrub_pii(raw);

    assert!(!scrubbed.contains("nguyen.van.a+test@gmail.com"));
    assert!(!scrubbed.contains("0912345678"));
    assert!(!scrubbed.contains("091 234 5678"));
    assert!(!scrubbed.contains("091-234-5678"));
    assert!(!scrubbed.contains("+84 91 234 5678"));
    assert!(!scrubbed.contains("84987654321"));
    assert!(!scrubbed.contains("84351234567"));
    assert!(!scrubbed.contains("079095012345"));
    assert!(!scrubbed.contains("4111-1111-1111-1111"));
    assert!(!scrubbed.contains("4111111111111111"));
    assert!(!scrubbed.contains("gw_live_0123456789abcdef0123456789abcdef"));
    assert!(!scrubbed.contains("sk-proj_AbCdEf1234567890"));
    assert!(!scrubbed.contains("gsk_liveKey1234567890"));
    assert!(!scrubbed.contains("AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz0123456"));
    assert!(!scrubbed.contains("AQ.FakeTestKey0123456789_abcdef-ghij"));
    assert!(!scrubbed.contains("nvapi-AbCdEf1234567890abcd"));
    assert!(!scrubbed.contains("hf_AbCdEf1234567890abcd"));
    assert!(!scrubbed.contains("eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"));

    // Normal Vietnamese text and benign numbers remain intact
    let clean_vn =
        "Xin chào Việt Nam! Đơn hàng #12345678 giá 150.000 VND ngày 03/12/2026 hoàn tất.";
    assert_eq!(scrub_pii(clean_vn), clean_vn);
}

#[test]
fn scrub_pii_redacts_expanded_api_key_prefixes_and_short_keys() {
    let raw = concat!(
        "gw=gw_live_abc_123456 ",
        "aiza=AIzaSy1234567890 ",
        "gem=gem_secret_01 ",
        "mis=mis_secret_02 ",
        "pk=pk_test_1234 ",
        "sk_under=sk_test_1234 ",
        "sk_dash=sk-12345678 ",
        "csk=csk-12345678 ",
        "nv=nvapi-12345678 ",
        "hf=hf_12345678 ",
        "aq=AQ.abcdef123456"
    );
    let scrubbed = scrub_pii(raw);
    for leaked in [
        "gw_live_abc_123456",
        "AIzaSy1234567890",
        "gem_secret_01",
        "mis_secret_02",
        "pk_test_1234",
        "sk_test_1234",
        "sk-12345678",
        "csk-12345678",
        "nvapi-12345678",
        "hf_12345678",
        "AQ.abcdef123456",
    ] {
        assert!(
            !scrubbed.contains(leaked),
            "expected '{leaked}' to be redacted in '{scrubbed}'"
        );
    }
    assert_eq!(scrubbed.matches("[REDACTED_API_KEY]").count(), 11);
}

#[test]
fn scrub_pii_redacts_ipv4_cmnd_extended_vn_phones_and_langfuse_public_keys() {
    let raw = concat!(
        "IP: 192.168.1.42, internal=http://10.0.0.1:8080/v1, ",
        "CMND: 123456789 và 024123456, ",
        "Phones: +84-91-234-5678, (+84) 912-345-678, (+84)2838251234, ",
        "02438251234, 024-3825-1234, 028 3822 9999, +84-24-3825-1234, ",
        "Langfuse: pk-lf-12345678-abcd-ef90."
    );

    let scrubbed = scrub_pii(raw);

    for leaked in [
        "192.168.1.42",
        "10.0.0.1",
        "123456789",
        "024123456",
        "+84-91-234-5678",
        "(+84) 912-345-678",
        "(+84)2838251234",
        "02438251234",
        "024-3825-1234",
        "028 3822 9999",
        "+84-24-3825-1234",
        "pk-lf-12345678-abcd-ef90",
    ] {
        assert!(
            !scrubbed.contains(leaked),
            "expected '{leaked}' to be redacted in '{scrubbed}'"
        );
    }

    assert_eq!(scrubbed.matches("[REDACTED_IP]").count(), 2);
    // 123456789 -> [REDACTED_NUM]; 024123456 matches VN_PLAIN_PHONE_RE (0\d{8,10}) -> [REDACTED_PHONE]
    assert_eq!(scrubbed.matches("[REDACTED_NUM]").count(), 1);
    assert_eq!(scrubbed.matches("[REDACTED_PHONE]").count(), 8);
    assert_eq!(scrubbed.matches("[REDACTED_API_KEY]").count(), 1);

    // Version numbers and Vietnamese prices remain untouched
    let benign = "Phiên bản v1.2.3.4 giá 150.000 VND, mã đơn #12345678.";
    assert_eq!(scrub_pii(benign), benign);
}

#[test]
fn canonical_rejects_nesting_beyond_max_depth_and_handles_2_pow_53() {
    let mut nested = serde_json::json!("leaf");
    for _ in 0..=MAX_CANONICAL_DEPTH {
        nested = serde_json::json!({ "k": nested });
    }
    let too_deep = CanonicalCacheInput {
        route_mode: Some("auto:fastest".into()),
        model_group: Some("auto:fastest".into()),
        tenant_scope: Some("t1".into()),
        response_format: Some(nested),
        ..Default::default()
    };
    assert!(matches!(
        canonical_cache_key(&too_deep),
        Err(CoreError::MaxDepthExceeded)
    ));

    let two_pow_53 = CanonicalCacheInput {
        route_mode: Some("auto:fastest".into()),
        model_group: Some("auto:fastest".into()),
        tenant_scope: Some("t1".into()),
        messages: Some(vec![serde_json::json!({
            "role": "user",
            "content": "hi",
            "limit": 9_007_199_254_740_992.0
        })]),
        ..Default::default()
    };
    let json = canonical_json(&two_pow_53).expect("2^53 canonical_json");
    assert!(json.contains("\"limit\":9007199254740992"));
}

#[test]
fn streaming_canonical_view_matches_owned_canonical_and_handles_non_ascii_keys() {
    let raw = include_str!("../../../test-vectors/canonical-cache-vectors.json");
    let parsed: VectorFile = serde_json::from_str(raw).expect("vector JSON should deserialize");

    for vec in &parsed.vectors {
        let view = vec.input.as_view();
        let mut streamed = Vec::new();
        write_canonical_json(&mut streamed, &view).expect("write_canonical_json");
        let streamed_str = String::from_utf8(streamed).expect("valid utf8");
        assert_eq!(streamed_str, vec.expected_canonical_json, "{}", vec.id);

        let streamed_hash = canonical_cache_key_ref(&view).expect("canonical_cache_key_ref");
        assert_eq!(streamed_hash, vec.expected_sha256, "{}", vec.id);
    }

    // Non-ASCII NFD object keys normalize and sort identically between owned and borrowed views.
    let nfd_key = "Tie\u{0302}\u{0301}ng";
    let nfc_key = "Tiếng";
    let obj_nfd = serde_json::json!({
        "z": 1,
        nfd_key: -0.0,
        "a": "Vie\u{0323}\u{0302}t"
    });
    let obj_nfc = serde_json::json!({
        "a": "Việt",
        nfc_key: 0,
        "z": 1
    });

    let owned_nfd = CanonicalCacheInput {
        route_mode: Some("auto:smart".into()),
        model_group: Some("auto:smart".into()),
        tenant_scope: Some("t1".into()),
        response_format: Some(obj_nfd),
        ..Default::default()
    };
    let view_nfc = CanonicalCacheInputView {
        route_mode: Some("auto:smart"),
        model_group: Some("auto:smart"),
        tenant_scope: Some("t1"),
        response_format: Some(&obj_nfc),
        ..Default::default()
    };

    assert_eq!(
        canonical_cache_key(&owned_nfd).unwrap(),
        canonical_cache_key_ref(&view_nfc).unwrap()
    );
}

#[test]
fn scrub_pii_cow_borrows_clean_text_and_preserves_regexset_precedence() {
    let clean = "Xin chào Việt Nam! Mã đơn #12345678 giá 250.000 VND, phiên bản v1.2.3.";
    let cow_clean = scrub_pii_cow(clean);
    assert!(
        matches!(cow_clean, Cow::Borrowed(s) if std::ptr::eq(s, clean)),
        "clean text must return Cow::Borrowed without allocation"
    );
    assert_eq!(scrub_pii(clean), clean);

    // Precedence: Bearer token eats an embedded API key; 16-digit card precedes 12-digit CCCD / 9-16 digit NUM.
    let mixed = concat!(
        "Auth: Bearer sk-embeddedSecret123456 ",
        "standalone=gw_live_token987654 ",
        "email=user@example.com ip=10.20.30.40 ",
        "card=4111-1111-1111-1111 phone=+84 912 345 678 ",
        "cccd=079095012345 cmnd=123456789"
    );
    let cow_mixed = scrub_pii_cow(mixed);
    assert!(matches!(cow_mixed, Cow::Owned(_)));
    assert_eq!(cow_mixed.as_ref(), scrub_pii(mixed));
    assert!(cow_mixed.contains("Auth: Bearer [REDACTED_TOKEN]"));
    assert!(cow_mixed.contains("standalone=[REDACTED_API_KEY]"));
    assert!(cow_mixed.contains("email=[REDACTED_EMAIL]"));
    assert!(cow_mixed.contains("ip=[REDACTED_IP]"));
    assert!(cow_mixed.contains("card=[REDACTED_CARD]"));
    assert!(cow_mixed.contains("phone=[REDACTED_PHONE]"));
    assert!(cow_mixed.contains("cccd=[REDACTED_CCCD]"));
    assert!(cow_mixed.contains("cmnd=[REDACTED_NUM]"));
}
