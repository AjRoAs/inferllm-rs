//! Names of languages, for the models that are asked in words.

/// Code, name in English and name in Chinese.
const NAMES: [(&str, &str, &str); 79] = [
    // Those of Hy-MT2.
    ("zh", "Chinese", "中文"),
    ("en", "English", "英语"),
    ("fr", "French", "法语"),
    ("pt", "Portuguese", "葡萄牙语"),
    ("es", "Spanish", "西班牙语"),
    ("ja", "Japanese", "日语"),
    ("tr", "Turkish", "土耳其语"),
    ("ru", "Russian", "俄语"),
    ("ar", "Arabic", "阿拉伯语"),
    ("ko", "Korean", "韩语"),
    ("th", "Thai", "泰语"),
    ("it", "Italian", "意大利语"),
    ("de", "German", "德语"),
    ("vi", "Vietnamese", "越南语"),
    ("ms", "Malay", "马来语"),
    ("id", "Indonesian", "印尼语"),
    ("tl", "Filipino", "菲律宾语"),
    ("hi", "Hindi", "印地语"),
    ("zh-hant", "Traditional Chinese", "繁体中文"),
    ("pl", "Polish", "波兰语"),
    ("cs", "Czech", "捷克语"),
    ("nl", "Dutch", "荷兰语"),
    ("km", "Khmer", "高棉语"),
    ("my", "Burmese", "缅甸语"),
    ("fa", "Persian", "波斯语"),
    ("gu", "Gujarati", "古吉拉特语"),
    ("ur", "Urdu", "乌尔都语"),
    ("te", "Telugu", "泰卢固语"),
    ("mr", "Marathi", "马拉地语"),
    ("he", "Hebrew", "希伯来语"),
    ("bn", "Bengali", "孟加拉语"),
    ("ta", "Tamil", "泰米尔语"),
    ("uk", "Ukrainian", "乌克兰语"),
    ("bo", "Tibetan", "藏语"),
    ("kk", "Kazakh", "哈萨克语"),
    ("mn", "Mongolian", "蒙古语"),
    ("ug", "Uyghur", "维吾尔语"),
    ("yue", "Cantonese", "粤语"),
    // Only Index-Translate.
    ("ro", "Romanian", "罗马尼亚语"),
    ("sv", "Swedish", "瑞典语"),
    ("el", "Greek", "希腊语"),
    ("da", "Danish", "丹麦语"),
    ("hu", "Hungarian", "匈牙利语"),
    ("fi", "Finnish", "芬兰语"),
    ("no", "Norwegian", "书面挪威语"),
    ("sk", "Slovak", "斯洛伐克语"),
    ("bg", "Bulgarian", "保加利亚语"),
    ("ca", "Catalan", "加泰罗尼亚语"),
    ("gl", "Galician", "加利西亚语"),
    ("eu", "Basque", "巴斯克语"),
    ("hr", "Croatian", "克罗地亚语"),
    ("sr", "Serbian", "塞尔维亚语"),
    ("sl", "Slovenian", "斯洛文尼亚语"),
    ("lt", "Lithuanian", "立陶宛语"),
    ("lv", "Latvian", "拉脱维亚语"),
    ("et", "Estonian", "爱沙尼亚语"),
    ("is", "Icelandic", "冰岛语"),
    ("ga", "Irish", "爱尔兰语"),
    ("cy", "Welsh", "威尔士语"),
    ("sq", "Albanian", "阿尔巴尼亚语"),
    ("mk", "Macedonian", "马其顿语"),
    ("af", "Afrikaans", "南非荷兰语"),
    ("sw", "Swahili", "斯瓦希里语"),
    ("hy", "Armenian", "亚美尼亚语"),
    ("ka", "Georgian", "格鲁吉亚语"),
    ("az", "Azerbaijani", "阿塞拜疆语"),
    ("uz", "Uzbek", "乌兹别克语"),
    ("ne", "Nepali", "尼泊尔语"),
    ("si", "Sinhala", "僧伽罗语"),
    ("lo", "Lao", "老挝语"),
    ("kn", "Kannada", "卡纳达语"),
    ("ml", "Malayalam", "马拉雅拉姆语"),
    ("pa", "Punjabi", "旁遮普语"),
    ("am", "Amharic", "阿姆哈拉语"),
    ("gn", "Guarani", "瓜拉尼语"),
    ("qu", "Quechua", "克丘亚语"),
    ("ht", "Haitian Creole", "海地克里奥尔语"),
    ("eo", "Esperanto", "世界语"),
    ("la", "Latin", "拉丁语"),
];
/// How many of them Hy-MT2 knows.
const HY_MT2: usize = 38;

/// The codes that [`names`] knows.
pub(crate) fn codes(only_hy_mt2: bool) -> Vec<&'static str> {
    NAMES[..if only_hy_mt2 { HY_MT2 } else { NAMES.len() }].iter().map(|n| n.0).collect()
}

/// The names in English and in Chinese of the language with a code such as `es`.
pub(crate) fn names(code: &str, only_hy_mt2: bool) -> Option<(&'static str, &'static str)> {
    let code = code.to_ascii_lowercase().replace('_', "-");
    let known = if only_hy_mt2 { &NAMES[..HY_MT2] } else { &NAMES[..] };
    let find = |code: &str| known.iter().find(|n| n.0 == code).map(|n| (n.1, n.2));
    match code.as_str() {
        "fil" => find("tl"),
        "nb" => find("no"),
        "zh-tw" | "zh-hk" => find("zh-hant"),
        // `es-AR` is `es`.
        _ => find(&code).or_else(|| find(code.split('-').next()?)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes() {
        assert_eq!(names("es-AR", true), Some(("Spanish", "西班牙语")));
        assert_eq!(names("zh_Hant", true), Some(("Traditional Chinese", "繁体中文")));
        assert_eq!(names("yue", true), Some(("Cantonese", "粤语")));
        assert_eq!((names("ca", true), names("ca", false).unwrap().0), (None, "Catalan"));
        assert_eq!(names("xx", false), None);
        let mut codes: Vec<&str> = NAMES.iter().map(|n| n.0).collect();
        codes.sort();
        codes.dedup();
        assert_eq!(codes.len(), NAMES.len());
    }
}
