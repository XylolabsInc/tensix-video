# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs

# SHA-256 over the published WebM and MD5 files, in that order.
VP9 = {
    "vp90-2-02-size-08x08": (
        "c21ae0a7f0eae0fce0879133e1d6bcd8be58bb4a06eb324571dd50d3f158115e",
        "f0c47947c2f5a0a3b455aeffef0ad1a3463e420bb1b9650d8408778d35806ce9",
    ),
    "vp90-2-02-size-08x10": (
        "1b10e6d0fd7a709dc2338940e823f5469421652ea38ba51a248d65450bf75ad4",
        "8abb2559635dea816c62775081f0bed8da098c605886a0123b7188a41735e4bc",
    ),
    "vp90-2-02-size-10x08": (
        "b2b562064c875f1d0e09d99a1453c67e025e3d8aa39091d137ab9cc05aef1c30",
        "269100bb30a427fb0bddf1cd7cf310ec7c339256d074466d911b6b63a8176bca",
    ),
    "vp90-2-02-size-16x16": (
        "b4cf64d46c631ae035e793d229f22b488de38c5b8d07a9b94dc6b4ce32c83a57",
        "734970082324bbc85f3ba461935775cbdb749d9b4b17c3f2933fa94c58d8973d",
    ),
    "vp90-2-02-size-18x18": (
        "5ce5cde5a497500bac39b65fc03c31b887dae124fdce9716510d5be1908af930",
        "aa9b401a0fa83a1f5a3b62f34758e64f759afc76c6f8f743462e4d5e17258019",
    ),
    "vp90-2-02-size-32x32": (
        "f5ab7f176ba36e4a5677275218453a8293e49445542611318abd118e081e607c",
        "49270aa1366922f03c76140634a969b757e66fc0c05344bcde7648e8c0d59a5e",
    ),
    "vp90-2-02-size-34x34": (
        "22375f24532c43df90d451dda73de422f36459c09a50b523a1ae0825be5d0edc",
        "9a80c375cbbf11801eddc64eea5036db062aa11583181c317a2d425e81e2589e",
    ),
    "vp90-2-02-size-34x64": (
        "8a9caff4f0808bbf0102f85f9bd8268c46e2d639263ca4042ef67ce72be1a8ed",
        "7f4fd839cf9b5af8e34e6525dba450cae25581a371b5ff47fbc0d86559008053",
    ),
    "vp90-2-02-size-34x66": (
        "88f707f7171e9082805fe787a7d20248a928a0ce1b590a19508c85d78797f642",
        "277899d62ac3a8ed212fd4b2ec8aaaf7953e1c99ee0c58f258861c9062f1695d",
    ),
    "vp90-2-02-size-64x64": (
        "108c5f1c4bcceb0318ee2887678ca2e92fea752db38ad9099eb236ce63ba60b3",
        "a3f6e09e19a69f32129b6f1b12deaa10a702dbb36d598dafc379df1fbf9c3aad",
    ),
    "vp90-2-02-size-64x66": (
        "7a751a7e08a3d9f6b6fedc0ce31c83ac455dfc8e5f13f2239a99c6e34b8e172b",
        "42fb08537fcb198e617321d939218fb8cb02b0efdc6d0ceb7ad8616da622ca5d",
    ),
    "vp90-2-02-size-66x66": (
        "749e4260de357b2704117389cd0a620f73f8229043d214528d1cc7d81524faaa",
        "96cdfc13db1458a93a3cecaf73acc5cee5ec8d5112a0406f7321d88fcee486e0",
    ),
    "vp90-2-02-size-130x132": (
        "2b30e067b1b5be1a28ca39bc661bba4987cf9f0ad2e26010138fba6c7a3dbb46",
        "b4d254e76f86c2d3c8019ac5dbe9774b21c96640b7414f089f20da898487398b",
    ),
    "vp90-2-02-size-351x287": (
        "4e8fa03af4fc90e97f0f0ac7f6808819586e8b063e369a7c47b13de443718b19",
        "bb7094ab6c422e1bbd35a150e823bc8fc483eded9d9f2cc3206baaaa240ccbb8",
    ),
    "vp90-2-02-size-352x287": (
        "2e3c233972c082fbb731bed5333d4e4fb43c1d4e98b312662b7b939f5830cb7d",
        "d00981732a6d7363d7a55ae218f2b0f5e69e4c85c897ea06d8124d863eb07305",
    ),
}

# Archive pattern, width, height, frames, archive SHA-256, coded SHA-256, I420 SHA-256.
H264 = {
    "hcafr1-c": (
        "FRExt/HCAFR1_*_C.zip", 352, 288, 10,
        "d0d83d03aef6065715c0f91d1b31a6c445c1d4ae58aac2505f856a1a54962f94",
        "bc6b6fe1d3860c88eb6564125c20c3cd272240bf6a22b4fb93876c64cb1b6e83",
        "0df5e4159c0eb2cf35887bed1a360b07f5eac989ec55d2f39055a62f9f7ed853",
    ),
    "ba1-d": (
        "BA1_*_D.zip", 176, 144, 17,
        "399eae2eb03f82fc291bdc4fe9cedd110b40a96368ffe1e1bcf9ff6436fa9df7",
        "90c84dee7e57151b80918e4b81910d33885fba2ce131fa119e1753c1892086fc",
        "99422021881d1e6aa94f2b5d7434553b294701d66ab77aa441ec23727b3a3d28",
    ),
    "basqp1-c": (
        "BASQP1_*_C.zip", 176, 144, 4,
        "f7cdbfaee43ff2e88b78d0b41ddcde83ac5148867e7b7df1759d97e0294f6c19",
        "14cf421b985e0e5f62ac01129ea56c343a9804a13d4bd16122916a3315e6b71c",
        "3dc1253bb64bd0411a0b4e41ec8dc95434c28f32e423f3fd4e5295c0ad7eba43",
    ),
    "ba2-d": (
        "*_BA2_D.zip", 176, 144, 17,
        "e0cefee7e9206d06cad7bbdbe1441b6566208d693bcebc4396fa896be3a2c8d4",
        "b7212b4610f8e64f7c894bbd70e48786061decaadbab623209c93ff061899a67",
        "3c5d9632971a37e8fb93aba15e41bf64fa86bdf9a746df09ff0c6e2fe134fba2",
    ),
    "caba3-b": (
        "CABA3_*_B.zip", 176, 144, 33,
        "375996d3de61bf6f7a58f48c46a477804636d118fe743501eef48c04fb3993cf",
        "dd84719d9049ba58dd168c523d9636cc3334268c291a75978630b652b3a3bf30",
        "d7818f876ab1afc5cf4932941ef031946cca1d10f3232458e98470a391c98584",
    ),
    "canl3-b": (
        "CANL3_*_B.zip", 176, 144, 17,
        "2398eca7b8da95820ccb025b37c1103d8abd9f9a06eb45ccc3b9704ab1f2ff2e",
        "ca3248a00e4a7ae20cd03c31f4fb32a3ef9865430d1af53dc9cf734d7fb6904a",
        "34ea053d32a4dfdd2e5dafc57f81aba21586ba4f6cc15c74f85f7661f7d888fb",
    ),
    "caba2-b": (
        "CABA2_*_B.zip", 176, 144, 17,
        "68c700914c0926b5dcb75ef3fe601a3434c1de3af6c4906a3573baf9998752db",
        "31fbacc6c673226cd8300613cd1826714adf1dc467165870952c3568c2e0a011",
        "53738fa0f84635b1c24597e249cdd7b1a9454c6ba28b94a5f5aaa29bb69d87e8",
    ),
    "cabastbr3-b": (
        "CABASTBR3_*_B.zip", 352, 288, 25,
        "6488ae24a721612d3dcbf5fbecafd3d3ae4896e7704b246a5bde2730e34074db",
        "b2da637b6447340e8a63764bee20a49c255e2b59a9520ce45a303a5402752177",
        "785309af8601d278741a2fe1d347250b069bccc4515e9569723ef4d60f959c69",
    ),
}

DEFAULT = ("vp90-2-02-size-08x08", "vp90-2-02-size-08x10", "ba1-d")

STAGES = {
    "vp9-keys": ["vp90-2-02-size-"+size for size in ("08x08", "08x10", "10x08", "16x16")],
    "vp9-inter": ["vp90-2-02-size-08x08", "vp90-2-02-size-66x66"],
    "h264-idr": ["ba1-d"],
    "h264-high-idr": ["hcafr1-c"],
    "h264-pb": ["ba2-d", "hcafr1-c"],
    "h264-pb-small": ["caba3-b"],
}


# SHA-256 of the normalized display-order frame list.
FRAME_LIST_SHA256 = {
    "ba1-d": "b8511c8037f61e266657ab3c8deaf2b57e6ced0fc2e67187aa16eda53dfa91f0",
    "caba3-b": "9f09997f10822bf75c2e584e9e5c42b72d12b4e9bb976567a46739a304c70f9f",
    "ba2-d": "9b68224c4bb99c6c862c77b826e86544217fbd4dd2a4d2e88445af5d2b1eacfe",
    "basqp1-c": "ddf568a9b19baec2084051240e378960e83571870627c2c9536dfb5a931bed3d",
    "caba2-b": "257557c58b5561c691ecc57a2ac7c457f9755ea5ab4dd86876298ae98e93f17c",
    "cabastbr3-b": "aa0276d3269e1c5b7e8f96aa0077a127627ccb5b02b02901c7e25524f42c6e67",
    "canl3-b": "6f34be24d25b8ed0ab23782b809cbb3693e0d06e6aa2721df1aad7f80941c628",
    "hcafr1-c": "862d2ad0a71d1b210e350aecde5e6e19cebc8522e73e64e8b830fe5e96450bfc",
    "vp90-2-02-size-08x08": "4f6a4525ff7d1d8598413382818bc87e64f654b20d1c069af63e2722fde074c1",
    "vp90-2-02-size-08x10": "74062bb8810c9bd7cf08a2d16ce5baeae6ca9b983eb35e704a40ed1841d7ff5b",
    "vp90-2-02-size-10x08": "819595d1d9b2d01f52058184af21c5bbdf7a901abbd450cb71b65f838f84a280",
    "vp90-2-02-size-130x132": "0bf57931688fbd3bc61707d2d2c99a5f0faf317db3a5c8ebda707c823833f928",
    "vp90-2-02-size-16x16": "64f372285f2085e1d3d24e6fcc5af239c5b56dfa94525a1f1a9e1875eadad57d",
    "vp90-2-02-size-18x18": "02ca87c97cecffb7e737b54a50680aed35f93581898873800046ccfd5d9256c9",
    "vp90-2-02-size-32x32": "ca02fe54960f4005c9c1a43062d0fddc6b7c460b7b220c138b0b428bd60d6403",
    "vp90-2-02-size-34x34": "b3f9bf727ac7547fa2b39fa35ec6ec17e5d10fca9b82c681d70a8d16dc05b8fa",
    "vp90-2-02-size-34x64": "d356eb4b06f3a0732ad40c453ee975453e1bd0dbf835c870440532af11a0f286",
    "vp90-2-02-size-34x66": "d60ac1af56f2e6493b4b7342c94fe2f2d9f38278c86bb8afc3b3c68aa571241f",
    "vp90-2-02-size-351x287": "6cb4dcaf8b107bfaaf0b346a3350100b409e604cb94260a02d2097e6448f8e60",
    "vp90-2-02-size-352x287": "af14aaea6db154dfdfa7904e5a07de75faf6bec3cb3dd66838e416b1d02cef7d",
    "vp90-2-02-size-64x64": "83aba8d42fcbf2c3bb756537a78f570b1d3172dd914a6fae0cdf48b4d418a960",
    "vp90-2-02-size-64x66": "4eeab64fbe38bf3f356d92711e287a18eb59956042948626854c3a4d3fa2a72b",
    "vp90-2-02-size-66x66": "63577dee2200248d64dc41a9a88a34bfe05f20f773b4ed9f4056740961727e2f",
}
