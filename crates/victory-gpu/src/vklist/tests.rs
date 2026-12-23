use std::sync::OnceLock;

use victory_shader::HwStage;

use super::*;
use crate::fence::FENCE_IIDS;
use crate::list::{ALLOCATOR_IIDS, LIST_IIDS};
use crate::object::{HRESULT, Iid, S_OK, slot};
use crate::pipeline::{
    Bytecode, ComputeHead, PIPELINE_IIDS, StreamDesc, Translated, create_compute, create_stream,
    prime_translation,
};
use crate::queue::for_tests::{execute_lists, queue};

const MIB: usize = 1 << 20;

#[test]
fn vk_cpu_root_cbvs_are_bound_on_16_bytes_for_the_aligned_load() {
    // H19: on 16 bytes as given; off them, `& !15` with the switch (the
    // shader's `Aligned 16` load), as given without it (`Aligned 4`).
    for at in [0u64, 0x10, 0x1_0000_0100, 0xFFFF_FFF0] {
        assert_eq!(root_cbv_at(at, true), at);
        assert_eq!(root_cbv_at(at, false), at);
    }
    let before = ROOT_CBV_OFF16.load(Relaxed);
    assert_eq!(root_cbv_at(0x1_0000_0104, true), 0x1_0000_0100);
    assert_eq!(root_cbv_at(0x1_0000_010C, true), 0x1_0000_0100);
    assert_eq!(root_cbv_at(0x1_0000_0104, false), 0x1_0000_0104);
    assert!(ROOT_CBV_OFF16.load(Relaxed) >= before + 3);
}

/// W40-2 `VICTORY_VK_TABLE_UAV_WRITE_SKIP`: a shader known to store to
/// no buffer claims none of its table UAVs; one that stores, and one not
/// translated (it may store), still claim; with the switch off every
/// shader claims, as before.
#[test]
fn table_uav_write_skip_claims_only_shaders_that_may_store() {
    assert!(!table_uav_writes(Some(false), true), "non-storing: skipped");
    assert!(table_uav_writes(Some(true), true), "storing: claimed");
    assert!(table_uav_writes(None, true), "untranslated: claimed");
    for stores in [Some(false), Some(true), None] {
        assert!(table_uav_writes(stores, false), "=0: {stores:?} claimed");
    }
}

/// vk-cut-sparse-dup: an unknown root SRV is named strongly to its
/// 4 MiB cell's end and weakly past it.
#[test]
fn unknown_root_srvs_are_weak_past_their_4_mib_cell() {
    let cell = 4u64 << 20;
    let a = 0x7_0000_0000u64 + 0x1000;
    let r = |s: u64, e: u64| Range { start: s, end: e };
    assert_eq!(
        unknown_srv_split(r(a, a + (1 << 30))),
        (
            r(a, 0x7_0000_0000 + cell),
            Some(r(0x7_0000_0000 + cell, a + (1 << 30)))
        )
    );
    // Within the cell: all strong.
    assert_eq!(unknown_srv_split(r(a, a + 0x800)), (r(a, a + 0x800), None));
    assert_eq!(
        unknown_srv_split(r(a, 0x7_0000_0000 + cell)),
        (r(a, 0x7_0000_0000 + cell), None)
    );
    // At a cell's start: the whole cell is strong.
    let b = 0x7_0000_0000u64;
    assert_eq!(
        unknown_srv_split(r(b, b + 2 * cell)),
        (r(b, b + cell), Some(r(b + cell, b + 2 * cell)))
    );
}

// --- fixtures ----------------------------------------------------------------------------

// DXIL of two tiny compute shaders (SM 6.6), compiled once with the Windows SDK's dxc 1.9
// (`-T cs_6_6 -E main`) from this source (ours, not a title's):
//
//   table: cbuffer UserData : register(b0, space0) { uint4 ud0; uint4 ud1; };
//          RWByteAddressBuffer rootDst : register(u2, space1);
//          [numthreads(64,1,1)] void main(uint3 t : SV_DispatchThreadID)
//          { RWByteAddressBuffer tab = ResourceDescriptorHeap[ud1.x >> 5];
//            tab.Store(t.x * 4, t.x * ud0.x + ud0.y);
//            rootDst.Store(t.x * 4, ud0.z + t.x); }
//   bias:  cbuffer UserData : register(b0, space0) { uint4 ud; };
//          ByteAddressBuffer src : register(t3, space1);
//          RWByteAddressBuffer dst : register(u2, space1);
//          [numthreads(8,1,1)] void main(uint3 t : SV_DispatchThreadID)
//          { dst.Store(t.x * 4, src.Load(ud.x + t.x * 4)); }
//
// The user data is the b0 of space 0, the root views the registers of space 1 by the title's
// root slot (`table`: constants in slot 0, a table in slot 1, a UAV in slot 2; `bias`: an SRV
// in slot 3 whose address bias is user data 0, a UAV in slot 2): the binding model of
// `victory_vk::shader::layout`.
/// 3504 bytes.
const CS_TABLE: &str = "\
        445842433394c372457f1230c63e6b1b01d8958d01000000b00d0000070000003c0000004c0000005c0000006c000000\
        f40000002c0700004807000053464930080000000000000200000000495347310800000000000000080000004f534731\
        0800000000000000080000005053563080000000340000000000000000000000000000000000000000000000ffffffff\
        050000000000000000000000400000000100000001000000010000000200000018000000020000000000000000000000\
        000000000d00000000000000070000000100000002000000020000000b0000000000000008000000006d61696e000000\
        000000005354415430060000660005008c0100004458494c0601000010000000180600004243c0de210c000083010000\
        0b82200002000000130000000781239141c80449061032399201840c250508191e048b628014450242920b42a4103214\
        3808184b0a32528848901420434688a500193242e4480e909122c4504151818ce183e58a042946065118000008000000\
        1b8ce0ffffffff074002a80d84f0ffffffff03206d3086ffffffff1f0009a800491800000300000013826042204c0806\
        00000000892000003300000032224809206485049322a484049322e384a19014124c8a8c0b84a44c10782300250014e6\
        08c0a00c630c22730408997b86cb9fb08790fc1068868540c19923084a81c648895459c040638c318619c48e1a2e7fc2\
        1e42f2b98d2a5662f291db46c4186314c20d34e8dd365cfe843d84e4af84e4509140a491f310d184101212c628041a28\
        923c68b8fc097b08c95f0969439a0111630c530a34e8485407024e93a68812267f85376c22b461880849daa8a2202214\
        0cc2c308c470882b1151074c0012b4a63d47000a00000000131472c08774608736688779680372c0870daf500e6dd00e\
        7a500e6d000f7a300772a0077320076d900e71a0077320076d900e78a0077320076d900e7160077a300772d006e93007\
        72a0077320076d900e7640077a600774d006e6100776a0077320076d600e7320077a300772d006e6600774a007764007\
        6de00e78a0077160077a300772a007764007439e0008000000000000000000863c04100001000000000000000c791420\
        00020000000000000018f2304000080000000000000030e4798000180000000000000060c82301011000000000000000\
        c090a702022000000000000000802c1010000000321e981419114c908c092647c604431a25500c2300455016055406e5\
        500a25511a8550200518502c9446006a807a8102020222d09e01203e0340790600000000791800006b0000001a034c90\
        460213448f0c6feced4d0c24c625c745c60646c625e606044526864c06c7ec46e6266543104c1086638230201b848198\
        200cc906c130288ccd6d1810829820641b0fb9b7373aa239ba09c2a04c1086658290581b1643590666681cc7013604cf\
        0481d38854cd95c91185d1854d10066603624492610c13b021a0361000540113842de35047063341189a09c2e04c1086\
        678230401384e49a200cd10461903628049619dac675dec7a18e2c6682304c1b14220c3231d036aef3be0dc3040663b0\
        61302e32982008c00660c3609cc1196c08d060c33098411a90680b4b739b2074d80461a0360c6d300c1b08830d3e37d8\
        5098c11a00d61bb048739ba39b9b200c15893437ba39267465785f73746f72652cead2dce8e636207120077390d10153\
        074c153636bb369734b23237ba294150850ccfc5ae4c6e2eedcd6d4a403421c373b10b63b32b939b121875c8f05ce6d0\
        c2c8cae49adec8cad8a6044819323c17b9b2b9b73ab9b1b2b9294155890ccf852e0fae2cc8cded8d2e8c2eedcd6d6e8a\
        40066950870ccfa5cc8d4e2e0fea2dcd8d6e6e4af0065dc8f05cc6deeadce8cae4e6a60475000000791800004c000000\
        3308801cc4e11c6614013d88433884c38c4280077978077398710ce6000fed100ef4800e330c421ec2c11dcea11c6630\
        053d88433884831bcc033dc8433d8c033dcc788c7470077b08077948877070077a700376788770208719cc110eec900e\
        e1300f6e300fe3f00ef0500e3310c41dde211cd8211dc2611e6630893bbc833bd04339b4033cbc833c84033bccf01476\
        60077b680737688772680737808770908770600776280776f8057678877780875f08877118877298877998812ceef00e\
        eee00ef5c00eec300362c8a11ce4a11ccca11ce4a11cdc611cca211cc4811dca6106d6904339c84339984339c84339b8\
        c33894433888033b94c32fbc833cfc823bd4033bb0c30cc421077c70037a288776808719d1430ef8e006e4200ee7e006\
        f6100ef2c00ee1900fef500ff4000000712000002000000056400d97ef3c3ed034ce044c440834c34218c1365cbef3f8\
        4240150511950e3094840108988fdcb61974c3e53b8f2f4404301121d00c0bf1450eb321cd8034860968c3e53b8f2f44\
        04301121d00c0bf1450e1312c06303d870f9cee34780b551454144ece444848fdcb60548c3e53b8f3f1d11010ce2e023\
        b76d000403200d0000000000484153481400000000000000efb4670eb3ac8fe4f68e48a4aa0e1eaf4458494c60060000\
        66000500980100004458494c0601000010000000480600004243c0de210c00008f0100000b8220000200000013000000\
        0781239141c80449061032399201840c250508191e048b628014450242920b42a41032143808184b0a32528848901420\
        434688a500193242e4480e909122c4504151818ce183e58a0429460651180000080000001b8ce0ffffffff074002a80d\
        84f0ffffffff03206d3086ffffffff1f0009a800491800000300000013826042204c0806000000008920000033000000\
        32224809206485049322a484049322e384a19014124c8a8c0b84a44c10782300250014e608c0a00c630c22730408997b\
        86cb9fb08790fc1068868540c19923084a81c648895459c040638c318619c48e1a2e7fc21e42f2b98d2a5662f291db46\
        c4186314c20d34e8dd365cfe843d84e4af84e4509140a491f310d184101212c628041a28923c68b8fc097b08c95f0969\
        439a0111630c530a34e8485407024e93a68812267f85376c22b461880849daa8a22022140cc2c308c470882b1151074c\
        0012b4a63d47000a00000000131472c08774608736688779680372c0870daf500e6dd00e7a500e6d000f7a300772a007\
        7320076d900e71a0077320076d900e78a0077320076d900e7160077a300772d006e9300772a0077320076d900e764007\
        7a600774d006e6100776a0077320076d600e7320077a300772d006e6600774a0077640076de00e78a0077160077a3007\
        72a007764007439e0000000000000000000000863c04100001000000000000000c79142000020000000000000018f230\
        4000080000000000000030e4798000180000000000000060c82301011000000000000000c090a7020220000000000000\
        00802c100c000000321e981419114c908c092647c604431a25500c253102500465514085508001944600a81728202020\
        02f11900ca330000791800003d0000001a034c90460213448f0c6feced4d0c24c625c745c60646c625e606044526864c\
        06c7ec46e6266543104c1086638230201b848198200cc9066130288ccd6d18108298200cca04219b084c108665823030\
        138404dab0280b333483f33c0fb0218026089c3441189a0d8822318a324cc08680da400051054c100480445b589adb04\
        a18b2608833341189e0dc3360c1b0825d3b80dc585015657858dcdaecd258daccc8d6e4a105421c373b12b939b4b7b73\
        9b12104dc8f05cecc2d8eccae4a604461d323c9739b430b232b9a637b232b6290152860ccf45ae6ceead4e6eac6c6e4a\
        50d521c3732973a393cb837a4b73a39b9b127400791800004c0000003308801cc4e11c6614013d88433884c38c428007\
        7978077398710ce6000fed100ef4800e330c421ec2c11dcea11c6630053d88433884831bcc033dc8433d8c033dcc788c\
        7470077b08077948877070077a700376788770208719cc110eec900ee1300f6e300fe3f00ef0500e3310c41dde211cd8\
        211dc2611e6630893bbc833bd04339b4033cbc833c84033bccf0147660077b6807376887726807378087709087706007\
        76280776f8057678877780875f08877118877298877998812ceef00eeee00ef5c00eec300362c8a11ce4a11ccca11ce4\
        a11cdc611cca211cc4811dca6106d6904339c84339984339c84339b8c33894433888033b94c32fbc833cfc823bd4033b\
        b0c30cc421077c70037a288776808719d1430ef8e006e4200ee7e006f6100ef2c00ee1900fef500ff400000071200000\
        2000000056400d97ef3c3ed034ce044c440834c34218c1365cbef3f84240150511950e3094840108988fdcb61974c3e5\
        3b8f2f4404301121d00c0bf1450eb321cd8034860968c3e53b8f2f4404301121d00c0bf1450e1312c06303d870f9cee3\
        4780b551454144ece444848fdcb60548c3e53b8f3f1d11010ce2e023b76d000403200d00612000003c0000001304412c\
        100000000c0000003466000a76a0ec4a76a030054aa374034aa16807ca12884c091401c539844e9943c81aa27310cb72\
        7873108aa27c000023060800826050798d9051230608008260507d8eb055230607008260208541141423060600826040\
        9841d38d181c000882c14306921006a3090150c183230608008260a0a4c1136cdb88c10180201848677005cc88c10180\
        20183c69701d63309a10001520329a3004250450cb19dc8881038020183070b01dc1277cdf5795c188c1018020183c6f\
        d03569309a1008153830627000200806521c8481648d18380008820143075f508c813006633006591a20000000000000\
    ";

/// 3620 bytes.
const CS_BIAS: &str = "\
        445842438fc53c7b7e5796b3205eeb0bbf6af43f01000000240e0000070000003c0000004c0000005c0000006c000000\
        0c010000700700008c07000053464930080000000000000000000000495347310800000000000000080000004f534731\
        0800000000000000080000005053563098000000340000000000000000000000000000000000000000000000ffffffff\
        050000000000000000000000080000000100000001000000010000000300000018000000020000000000000000000000\
        000000000d00000000000000040000000100000003000000030000000b00000000000000070000000100000002000000\
        020000000b0000000000000008000000006d61696e00000000000000535441545c06000066000500970100004458494c\
        0601000010000000440600004243c0de210c00008e0100000b82200002000000130000000781239141c8044906103239\
        9201840c250508191e048b628018450242920b42c41032143808184b0a32628848901420434688a500193242e4480e90\
        1123c4504151818ce183e58a0431460651180000080000001b8ce0ffffffff074002a80d84f0ffffffff03206d3086ff\
        ffffff1f0009a800491800000300000013826042204c080600000000892000004000000032228809206485041323a484\
        041323e384a19014124c8c8c0b84c44c1084c1084009000ae608c0a00cc330103147809071cf70f913f610921f02cdb0\
        102838ca020cc8300cc330180325370d973f610f21f92b21adc4e423b78d8a611886a11ccb800c83311073d470f913f6\
        1092cf6d54b112938fdc36228661180ae10cc840cf6dc3e54fd84348fe4a480e1509441a390f114d08212161180a810c\
        4844d241c3e54fd84348fe4a481bd20c881886c19823084a810cd450913510709834459430f91b3611da304484246d54\
        5110110a06ca4e93a68812267f85376c22b461880849daa8a22022140cb40d2310c321ae44441d300128e8c89b230005\
        00000000131472c08774608736688779680372c0870daf500e6dd00e7a500e6d000f7a300772a0077320076d900e71a0\
        077320076d900e78a0077320076d900e7160077a300772d006e9300772a0077320076d900e7640077a600774d006e610\
        0776a0077320076d600e7320077a300772d006e6600774a0077640076de00e78a0077160077a300772a007764007439e\
        0008000000000000000000863c04100001000000000000000c79122000040000000000000018f23040000c0000000000\
        000030e4798000180000000000000060c82301011000000000000000c090c702022000000000000000802c100e000000\
        321e981419114c908c092647c604431a4aa0184600caa02c8aa040caa1144aa3100aa23ca81a0120b040889b01206f06\
        80be1900d2660000791800006b0000001a034c90460213448f0c6feced4d0c24c625c745c60646c625e606044526864c\
        06c7ec46e6266543104c1086638230201b848198200cc906c130288ccd6d181082982068198739b9b109c2a04c108665\
        436228cbc00c8d016c089c09026771209ba39b200ccc04a1a2362c06140dd2d04cd3046c08a809c28711a99a2b93230a\
        a30b9b200ccd06c4b02ec318306043906d209e4a032608de45a18e6c8230381384e199200cd0046188362044c718de07\
        0661b041c0c460c3607063304110800dc086c1300333d8109cc1866128033420d11696e6364100836a8230481b063618\
        860d84b10661d0061b8a32500360730316696e7374731384612291e646374784ae0cef8bed2d8c8c095d19ded71cdd9b\
        5c198bba3437bab90d0a1cc4811c0c7330d0c1500743153636bb369734b23237ba294150850ccfc5ae4c6e2eedcd6d4a\
        403421c373b10b63b32b939b121875c8f05ce6d0c2c8cae49adec8cad8a6044819323c17b9b2b9b73ab9b1b2b9298156\
        890ccf852e0fae2cc8cded8d2e8c2eedcd6d6e8a30066850870ccfa5cc8d4e2e0fea2dcd8d6e6e4ae0065dc8f05cc6de\
        eadce8cae4e6a60475000000791800004c0000003308801cc4e11c6614013d88433884c38c4280077978077398710ce6\
        000fed100ef4800e330c421ec2c11dcea11c6630053d88433884831bcc033dc8433d8c033dcc788c7470077b08077948\
        877070077a700376788770208719cc110eec900ee1300f6e300fe3f00ef0500e3310c41dde211cd8211dc2611e663089\
        3bbc833bd04339b4033cbc833c84033bccf0147660077b680737688772680737808770908770600776280776f8057678\
        877780875f08877118877298877998812ceef00eeee00ef5c00eec300362c8a11ce4a11ccca11ce4a11cdc611cca211c\
        c4811dca6106d6904339c84339984339c84339b8c33894433888033b94c32fbc833cfc823bd4033bb0c30cc421077c70\
        037a288776808719d1430ef8e006e4200ee7e006f6100ef2c00ee1900fef500ff4000000712000002000000056400d97\
        ef3c3ed034ce044c440834c34218c1365cbef3f84240150511950e3094840108988fdcb61974c3e53b8f2f4404301121\
        d00c0bf1450eb321cd8034860d5cc3e53b8f1f01d646150511950e30f8c86d9b00365cbef3f811606d545110113b3911\
        e123b76d01d270f9cee34f4744008338f8c86d1b00c1004803000000000000004841534814000000000000001b9bab85\
        a55e5821854a7b2d55a835ac4458494c9006000066000500a40100004458494c0601000010000000780600004243c0de\
        210c00009b0100000b82200002000000130000000781239141c80449061032399201840c250508191e048b6280184502\
        42920b42c41032143808184b0a32628848901420434688a500193242e4480e901123c4504151818ce183e58a04314606\
        51180000080000001b8ce0ffffffff074002a80d84f0ffffffff03206d3086ffffffff1f0009a8004918000003000000\
        13826042204c080600000000892000004000000032228809206485041323a484041323e384a19014124c8c8c0b84c44c\
        1084c1084009000ae608c0a00cc330103147809071cf70f913f610921f02cdb0102838ca020cc8300cc330180325370d\
        973f610f21f92b21adc4e423b78d8a611886a11ccb800c83311073d470f913f61092cf6d54b112938fdc36228661180a\
        e10cc840cf6dc3e54fd84348fe4a480e1509441a390f114d08212161180a810c4844d241c3e54fd84348fe4a481bd20c\
        881886c19823084a810cd450913510709834459430f91b3611da304484246d545110110a06ca4e93a68812267f85376c\
        22b461880849daa8a22022140cb40d2310c321ae44441d300128e8c89b23000500000000131472c08774608736688779\
        680372c0870daf500e6dd00e7a500e6d000f7a300772a0077320076d900e71a0077320076d900e78a0077320076d900e\
        7160077a300772d006e9300772a0077320076d900e7640077a600774d006e6100776a0077320076d600e7320077a3007\
        72d006e6600774a0077640076de00e78a0077160077a300772a007764007439e0000000000000000000000863c041000\
        01000000000000000c79122000040000000000000018f23040000c0000000000000030e4798000180000000000000060\
        c82301011000000000000000c090c702022000000000000000802c100c000000321e981419114c908c092647c604431a\
        4aa0184a6204a00ccaa2080aa4100a82aa1100020b84b81900fa6600489b010079180000430000001a034c9046021344\
        8f0c6feced4d0c24c625c745c60646c625e606044526864c06c7ec46e6266543104c1086638230201b848198200cc906\
        6130288ccd6d18108298200cca0441ab084c1086658230301b126561866670146043f04c10b86982303413842adab028\
        11334883334d13b021a026081f3541189c0d8862318a325cc08600db404055064c100480445b589adb04010ca409c2f0\
        4c100668c3f00dc30642e93c30d8506c1ca08541153636bb369734b23237ba294150850ccfc5ae4c6e2eedcd6d4a4034\
        21c373b10b63b32b939b121875c8f05ce6d0c2c8cae49adec8cad8a6044819323c17b9b2b9b73ab9b1b2b9294156870c\
        cfa5cc8d4e2e0fea2dcd8d6e6e4a100600000000791800004c0000003308801cc4e11c6614013d88433884c38c428007\
        7978077398710ce6000fed100ef4800e330c421ec2c11dcea11c6630053d88433884831bcc033dc8433d8c033dcc788c\
        7470077b08077948877070077a700376788770208719cc110eec900ee1300f6e300fe3f00ef0500e3310c41dde211cd8\
        211dc2611e6630893bbc833bd04339b4033cbc833c84033bccf0147660077b6807376887726807378087709087706007\
        76280776f8057678877780875f08877118877298877998812ceef00eeee00ef5c00eec300362c8a11ce4a11ccca11ce4\
        a11cdc611cca211cc4811dca6106d6904339c84339984339c84339b8c33894433888033b94c32fbc833cfc823bd4033b\
        b0c30cc421077c70037a288776808719d1430ef8e006e4200ee7e006f6100ef2c00ee1900fef500ff400000071200000\
        2000000056400d97ef3c3ed034ce044c440834c34218c1365cbef3f84240150511950e3094840108988fdcb61974c3e5\
        3b8f2f4404301121d00c0bf1450eb321cd8034860d5cc3e53b8f1f01d646150511950e30f8c86d9b00365cbef3f81160\
        6d545110113b3911e123b76d01d270f9cee34f4744008338f8c86d1b00c100480300000061200000350000001304412c\
        100000000f00000034cc0094ec40c10e9446e906945d590a942550610a90510223004540d11c42e6cc2130ca1c42a710\
        3507d134c73707b12c0718cc41288a1206000000230608008260608941346cd78801028020185863200d1e3662800020\
        080616194c0318642306070082602099c1142423060600826040ac812406230607008260f0a481248cc1684200d42006\
        57420023060700826020b141863823060a008260c0bc811508dc3406a3090130627000200806d21b700c3462e0002008\
        06c91c5c81f109dff75966800000000000000000\
    ";

fn hex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
        .collect()
}

fn user(index: u32, slot: u8, root: RootType, dword: u32) -> UserData {
    UserData {
        index,
        slot,
        root,
        dword,
    }
}

/// A translated compute shader of `dxil` with this user data and these root views.
fn translated(dxil: Vec<u8>, user_data: Vec<UserData>, srvs: Vec<u8>, uavs: Vec<u8>) -> Translated {
    Translated {
        host: host_shader(dxil, user_data, srvs, uavs),
        used: Vec::new(),
        stores: true,
    }
}

fn host_shader(
    dxil: Vec<u8>,
    user_data: Vec<UserData>,
    srvs: Vec<u8>,
    uavs: Vec<u8>,
) -> HostShader {
    HostShader {
        stage: HwStage::Cs,
        dxil,
        user_data,
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: srvs,
        root_uavs: uavs,
        root_indexed_views: Vec::new(),
        record_srvs: Vec::new(),
        half_views: Vec::new(),
    }
}

// --- pure helpers (CPU) ------------------------------------------------------------------

// P5, vk-lead 12-02: the user-data words of a stage as `draw::State::bind` computes
// them: a table is its byte offset in the heap that holds it (0 and a count when it lies in
// none), constants are their dwords, an argument the title did not set is 0 and counted,
// `ViewBias` is the root view's address & 15, a buffer-view address is the title address of
// the view at that table entry (low and high halves), and a shader that finds title memory
// by address is refused.
#[test]
fn vk_cpu_user_words_follow_the_title_roots() {
    let heap = |h: u64| (0x1000..0x9000).contains(&h).then_some(0x1000);
    let roots = [
        Root::Constants(vec![7, 8, 9]),
        Root::Table(0x1140),
        Root::View(0x2_0000_0014),
        Root::Table(0xdead_0000),
        Root::None,
    ];
    let entry = |at: u64| (at == 0x1140 + 3 * 4).then_some(0x1_2345_6780);
    let data = [
        user(0, 0, RootType::Constants, 0),
        user(1, 0, RootType::Constants, 2),
        user(2, 1, RootType::Table, 0),
        user(3, 2, RootType::Other(USER_VIEW_BIAS), 0),
        user(4, 1, RootType::Other(USER_VIEW_ADDRESS), 3),
        user(5, 1, RootType::Other(USER_VIEW_ADDRESS + 1), 3),
        // A table outside the bound heaps, an argument not set, a constant past the end.
        user(6, 3, RootType::Table, 0),
        user(7, 4, RootType::Constants, 0),
        user(8, 0, RootType::Constants, 5),
        // A host value this build does not know.
        user(9, 0, RootType::Other(0x1ff), 0),
    ];
    let w = user_words(&data, 12, &roots, heap, entry, None).expect("no memory path");
    assert_eq!(
        w.words,
        [7, 9, 0x140, 4, 0x2345_6780, 1, 0, 0, 0, 0, 0, 0],
        "constants, a table's offset in its heap, the view's bias, its address halves"
    );
    assert_eq!(
        (w.unset, w.outside, w.no_address, w.unknown),
        (1, 1, 0, 1),
        "one argument not set, one table outside the heaps, one host value unknown"
    );
    // A buffer view that is not there reads 0 and is counted.
    let none = |_: u64| None;
    let w = user_words(
        &[user(0, 1, RootType::Other(USER_VIEW_ADDRESS), 0)],
        4,
        &roots,
        heap,
        none,
        None,
    )
    .expect("no memory path");
    assert_eq!((w.words[0], w.no_address), (0, 1));
    // The memory directory's base: the path's base slot when it is bound
    // (vk-lead 12-03), else the call is skipped for the memory path.
    assert_eq!(
        user_words(
            &[user(0, 0, RootType::Other(USER_MEMORY_BASE), 0)],
            4,
            &roots,
            heap,
            none,
            None
        ),
        Err(Skip::MemoryPath)
    );
    let w = user_words(
        &[user(2, 0, RootType::Other(USER_MEMORY_BASE), 0)],
        4,
        &roots,
        heap,
        none,
        Some(1_245_184),
    )
    .expect("the path is bound");
    assert_eq!(w.words, [0, 0, 1_245_184, 0]);
}

// The words live on the stack up to 64 and in a Vec past that, the same either way.
#[test]
fn vk_cpu_user_words_past_the_inline_64_read_the_same() {
    let roots = [Root::Constants((0..80).collect())];
    let heap = |_: u64| None;
    let none = |_: u64| None;
    for len in [0usize, 1, 63, 64, 65, 80] {
        let data: Vec<UserData> = (0..len as u32)
            .map(|i| user(i, 0, RootType::Constants, i))
            .collect();
        let w = user_words(&data, len, &roots, heap, none, None).expect("no memory path");
        let want: Vec<u32> = (0..len as u32).collect();
        assert_eq!(&*w.words, &want[..], "{len} words");
        let mut copy = w.words.clone();
        if len > 0 {
            copy[len - 1] = 7;
            assert_ne!(copy, w.words, "{len} words: a change is seen");
        }
        assert_eq!(format!("{:?}", w.words), format!("{want:?}"));
    }
}

// P5, vk-lead 12-02: a root view is named to the recorder by its place among the stage's
// root views (`RootLayout::root_views`, ordered by register then kind), not by its root slot.
#[test]
fn vk_cpu_a_draw_is_watched_if_any_of_its_stages_is_and_the_ring_keeps_the_last() {
    // r1q (run 1133: the watch looked at dispatches only, and the faulting shader was a
    // pixel shader): a draw is watched when any stage's hash is listed, in any case.
    let w = watch_list(" D126BCAE5D5D8D26 ,17af15c4015cb4b6,,");
    assert_eq!(w, ["d126bcae5d5d8d26", "17af15c4015cb4b6"]);
    assert!(watched_in(&w, &["089d6271be6650ef", "d126bcae5d5d8d26"]));
    assert!(!watched_in(&w, &["089d6271be6650ef"]));
    assert!(!watched_in(&[], &["d126bcae5d5d8d26"]));
    let call = |key: &str, i: usize| Watched {
        key: key.into(),
        text: format!("{key} {i}"),
        tables: vec![],
        t1: None,
        frame: 0,
        t2_said: false,
        call: i as u64,
        snap: None,
        seq: 0,
        ran: None,
        vsnaps: vec![],
    };
    let mut q = std::collections::VecDeque::new();
    for i in 0..(WATCHED_KEPT + 3) {
        push_watched(&mut q, call("d126", i));
    }
    assert_eq!(q.len(), WATCHED_KEPT);
    assert_eq!(q.front().map(|w| w.text.as_str()), Some("d126 3"));
    assert_eq!(tables_state(&[]), "");
    assert_eq!(
        watch_key(&w, &["089d6271be6650ef", "D126BCAE5D5D8D26"]).as_deref(),
        Some("d126bcae5d5d8d26")
    );
}

#[test]
fn vk_cpu_words_near_a_fault_address_are_named_with_their_offsets() {
    // r1t (main 12-03): a root view's memory is searched for a pointer that lands near a
    // fault range (16 MiB either side); zero never matches.
    let ranges = [
        (1, 0x8198_0000u64, 0x8198_1000u64),
        (0, 0xd713_b000, 0xd713_c000),
    ];
    let words: [u64; 6] = [
        0,
        0x8198_0040,
        0x1234,
        0x8098_0000,
        0xd800_0000,
        0x7198_0000,
    ];
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(
        near_fault(&bytes, &ranges),
        [(8, 0x8198_0040), (24, 0x8098_0000), (32, 0xd800_0000)]
    );
    assert!(near_fault(&[0; 64], &ranges).is_empty());
}

#[test]
fn vk_cpu_a_frequent_watched_draw_does_not_push_out_a_rare_dispatch() {
    // r1t (runs 1139/1140): with one ring of 6 for every watched shader, the frequent
    // d126 draws after 89d08e5's one dispatch would push it out before the loss is seen.
    // Each listed hash keeps its own last WATCHED_KEPT calls.
    let call = |key: &str, i: usize| Watched {
        key: key.into(),
        text: format!("{key} {i}"),
        tables: vec![],
        t1: None,
        frame: 0,
        t2_said: false,
        call: i as u64,
        snap: None,
        seq: 0,
        ran: None,
        vsnaps: vec![],
    };
    let mut q = std::collections::VecDeque::new();
    push_watched(&mut q, call("89d08e561897d4e5", 0));
    for i in 0..50 {
        push_watched(&mut q, call("d126bcae5d5d8d26", i));
    }
    let texts: Vec<&str> = q.iter().map(|w| w.text.as_str()).collect();
    assert_eq!(texts.len(), WATCHED_KEPT + 1);
    assert_eq!(texts[0], "89d08e561897d4e5 0");
    assert_eq!(texts[WATCHED_KEPT], "d126bcae5d5d8d26 49");
}

#[test]
fn vk_cpu_a_title_threads_waits_stay_within_its_budget() {
    // vk-lead 12-02 (run 1119): a thread may wait wait_budget() per WAIT_WINDOW in all;
    // a new window gives the budget back.
    let t0 = Instant::now();
    let budget = wait_budget();
    let mut b = WaitBudget::new(t0);
    assert_eq!(b.allowed(t0), budget);
    b.spend(budget - Duration::from_millis(500));
    assert_eq!(
        b.allowed(t0 + Duration::from_secs(3)),
        Duration::from_millis(500)
    );
    b.spend(Duration::from_millis(700));
    assert_eq!(
        b.allowed(t0 + Duration::from_secs(4)),
        Duration::ZERO,
        "spent"
    );
    assert_eq!(b.allowed(t0 + WAIT_WINDOW), budget, "a new window");
    assert!(
        budget * 3 < Duration::from_secs(30),
        "far inside the title's watchdog"
    );
}

#[test]
fn vk_cpu_view_index_is_the_place_among_the_root_views() {
    let layout = RootLayout::for_title(&[1], &[3, 5], &[2], 4, true);
    assert_eq!(view_index(&layout, 1, RootViewKind::Cbv), Some(0));
    assert_eq!(view_index(&layout, 2, RootViewKind::Uav), Some(1));
    assert_eq!(view_index(&layout, 3, RootViewKind::Srv), Some(2));
    assert_eq!(view_index(&layout, 5, RootViewKind::Srv), Some(3));
    assert_eq!(
        view_index(&layout, 2, RootViewKind::Srv),
        None,
        "wrong kind"
    );
    assert_eq!(
        view_index(&layout, 9, RootViewKind::Uav),
        None,
        "not a view"
    );
}

// P5, vk-lead 12-02: the host-owned root views a shader may read: the strides table is ours
// to give; the memory directory (and the fault notes) are the path vk does not support yet
// and skip the draw as such; the other options of the D3D12 host (records, rows) are
// skipped as host views.
#[test]
fn vk_cpu_host_owned_root_views_are_given_or_skipped() {
    use victory_shader::emit::{SLOT_FAULTS, SLOT_MEMORY, SLOT_RECORDS};
    let with = |srvs: Vec<u8>, uavs: Vec<u8>| host_shader(Vec::new(), Vec::new(), srvs, uavs);
    assert_eq!(
        host_views(&with(vec![3, SLOT_STRIDES], vec![2]), false),
        Ok(())
    );
    assert_eq!(
        host_views(&with(vec![SLOT_STRIDES, SLOT_MEMORY], vec![]), false),
        Err(Skip::MemoryPath)
    );
    assert_eq!(
        host_views(&with(vec![], vec![SLOT_FAULTS]), false),
        Err(Skip::MemoryPath)
    );
    // vk-lead 12-03: with the memory path bound, its slots are given.
    assert_eq!(
        host_views(
            &with(vec![SLOT_STRIDES, SLOT_MEMORY], vec![SLOT_FAULTS]),
            true
        ),
        Ok(())
    );
    assert!(uses_memory(&with(vec![SLOT_MEMORY], vec![])));
    assert!(!uses_memory(&with(vec![SLOT_STRIDES], vec![2])));
    assert_eq!(
        host_views(&with(vec![SLOT_RECORDS], vec![]), true),
        Err(Skip::HostView)
    );
}

// --- under vk, on the card ---------------------------------------------------------------

/// Runs the test in a child with the vk backend (latched once per
/// process). `true` in the child, where the test does its work. Run
/// through `gpu-test.sh` (it sets `VICTORY_GPU_LOCK`, which the child
/// inherits).
fn in_vk(name: &str) -> bool {
    if crate::backend::on() {
        return true;
    }
    crate::test_child::run_in_child(
        "vklist",
        &["vklist::tests::gpu_vk_"],
        &[("VICTORY_BACKEND", "vk"), ("VICTORY_VK_VVL", "1")],
        &format!("{name}: the backend is chosen once per process"),
    );
    false
}

/// In the child: the vk backend exists, and the arena glue is attached.
// vk-lead 12-02 (rung 1, run 1114): the vk backend gives the translator its host wave (the
// card's widest subgroup), as the D3D12 host does at its device; it was 0 under vk, so console
// wave64 compute programs never got their 32-lane forms. Fails on the code before (0).
#[test]
fn gpu_vk_the_backend_gives_the_translator_its_host_wave() {
    if !in_vk("gpu_vk_the_backend_gives_the_translator_its_host_wave") {
        return;
    }
    backend();
    let lanes = crate::backend::HOST_MAX_WAVE.load(std::sync::atomic::Ordering::Relaxed);
    assert!(lanes == 32 || lanes == 64, "host wave {lanes}");
}

fn backend() -> &'static Backend {
    crate::vk_arenas::register();
    crate::backend::vk().expect("the vk backend is made in the child")
}

fn vvl_clean() {
    let (errors, _warnings, first) = victory_vk::device::take_messages();
    assert_eq!(errors, 0, "validation errors: {first:?}");
}

/// 32 MiB of write-watched title memory, a class A reservation the card
/// imports when it first names an address in it. Never freed.
fn title() -> usize {
    static AT: OnceLock<usize> = OnceLock::new();
    *AT.get_or_init(|| {
        backend();
        let mem = victory_vk::platform::host_alloc(32 * MIB, true).expect("title memory");
        assert!(mem.write_watch, "the title's memory is write-watched");
        let (at, len) = (mem.ptr as usize, mem.len);
        // Class A: cached private memory, reserved and committed at once.
        crate::vk_arenas::on_reserved(at, len, 0x2004, 0x3000);
        crate::vk_arenas::on_committed(at, len);
        at
    })
}

/// 32 MiB of write-watched class A title memory at a title address below 128 GiB, where
/// the memory directory reaches (`title` is a host address above 2^40, which a 40-bit
/// address cannot name). Made as `title` makes its region, at the first free hint from
/// 64 GiB up. Never freed.
fn low_title() -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    static AT: OnceLock<usize> = OnceLock::new();
    *AT.get_or_init(|| {
        backend();
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        const LEN: usize = 32 * MIB;
        const LIMIT: u64 = 1 << 37;
        let mut hint = 1u64 << 36;
        loop {
            assert!(
                hint + (LEN as u64) <= LIMIT,
                "no free title address below 128 GiB"
            );
            // SAFETY: a new region at a hint address, `LEN` bytes, read-write; the pointer
            // is checked for null before any use.
            let p = unsafe {
                VirtualAlloc(
                    hint as *const _,
                    LEN,
                    MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                    PAGE_READWRITE,
                )
            };
            if !p.is_null() {
                let at = p as usize;
                // Class A: cached private memory, reserved and committed at once.
                crate::vk_arenas::on_reserved(at, LEN, 0x2004, 0x3000);
                crate::vk_arenas::on_committed(at, LEN);
                return at;
            }
            hint += 64 * MIB as u64;
        }
    })
}

/// The title writes `words` at `at`.
fn put_words(at: usize, words: &[u32]) {
    for (i, w) in words.iter().enumerate() {
        // SAFETY: inside the title memory of `title`, 4-aligned, nothing else uses it.
        unsafe { ((at + i * 4) as *mut u32).write_volatile(*w) };
    }
}

/// `n` words at `at`.
fn get_words(at: usize, n: usize) -> Vec<u32> {
    (0..n)
        // SAFETY: as `put_words`.
        .map(|i| unsafe { ((at + i * 4) as *const u32).read_volatile() })
        .collect()
}

fn release(o: This) -> u32 {
    slot::<extern "system" fn(This) -> u32>(o, 0x10)(o)
}

fn dev() -> This {
    crate::device::device()
}

/// Whether `done` became true within `limit` (polled).
fn within(limit: Duration, mut done: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    loop {
        if done() {
            return true;
        }
        if start.elapsed() >= limit {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// A descriptor heap of the title (shader-visible views placed in title memory).
struct TitleHeap {
    this: This,
    start: u64,
}

impl TitleHeap {
    fn handle(&self, i: u32) -> u64 {
        self.start + u64::from(i) * 32
    }
}

impl Drop for TitleHeap {
    fn drop(&mut self) {
        release(self.this);
    }
}

/// `CreateDescriptorHeap` through the device's table: `count` shader-visible views placed
/// at `at`.
fn make_heap(count: u32, at: usize) -> TitleHeap {
    #[repr(C)]
    struct Extended {
        kind: u32,
        count: u32,
        flags: u32,
        nodes: u32,
        address: u64,
        size: u64,
    }
    let d = Extended {
        kind: 0,
        count,
        flags: 1,
        nodes: 0,
        address: at as u64,
        size: u64::from(count) * 32,
    };
    let mut out: This = std::ptr::null();
    let create = slot::<extern "system" fn(This, *const Extended, *const Iid, *mut This) -> HRESULT>(
        dev(),
        0x70,
    );
    assert_eq!(
        create(dev(), &d, &crate::descriptor::HEAP_IIDS[0], &mut out),
        S_OK
    );
    let start = slot::<extern "system" fn(This) -> u64>(out, 0x48)(out);
    TitleHeap { this: out, start }
}

/// `CreateUnorderedAccessView` of a raw buffer view of `words` 32-bit words at title address
/// `at`, as the title writes it (the placed form, the PC layout of the view).
fn create_raw_uav(handle: u64, at: u64, words: u32) {
    let mut resource = [0u32; 14];
    resource[0] = 1;
    resource[4] = 0x10000;
    let view: [u32; 16] = [
        0,
        1,
        0,
        0,
        words,
        0,
        0,
        0,
        1,
        0,
        at as u32,
        (at >> 32) as u32,
        0,
        0,
        0,
        0,
    ];
    slot::<extern "system" fn(This, *const [u32; 14], *const [u32; 16], u64)>(dev(), 0x238)(
        dev(),
        &resource,
        &view,
        handle,
    );
}

/// The compute pipeline the title makes of `container`.
fn compute_pso(container: &[u8]) -> This {
    let head = ComputeHead {
        root: std::ptr::null(),
        stage: Bytecode {
            code: container.as_ptr(),
            size: container.len(),
        },
    };
    let mut p: This = std::ptr::null();
    assert_eq!(
        create_compute(std::ptr::null(), &head, &PIPELINE_IIDS[0], &mut p),
        S_OK
    );
    p
}

// The list's methods, by their slot in the title's (older) list layout.
fn allocator() -> This {
    let mut a: This = std::ptr::null();
    let create =
        slot::<extern "system" fn(This, u32, *const Iid, *mut This) -> HRESULT>(dev(), 0x48);
    assert_eq!(create(dev(), 0, &ALLOCATOR_IIDS[0], &mut a), S_OK);
    a
}
fn new_list(allocator: This, pipeline: This) -> This {
    let mut l: This = std::ptr::null();
    let create = slot::<
        extern "system" fn(This, u32, u32, This, This, *const Iid, *mut This) -> HRESULT,
    >(dev(), 0x60);
    assert_eq!(
        create(dev(), 0, 0, allocator, pipeline, &LIST_IIDS[0], &mut l),
        S_OK
    );
    l
}
fn close(l: This) -> HRESULT {
    slot::<extern "system" fn(This) -> HRESULT>(l, 0x48)(l)
}
fn reset(l: This, allocator: This, pipeline: This) -> HRESULT {
    slot::<extern "system" fn(This, This, This) -> HRESULT>(l, 0x50)(l, allocator, pipeline)
}
fn dispatch(l: This, x: u32, y: u32, z: u32) {
    slot::<extern "system" fn(This, u32, u32, u32)>(l, 0x70)(l, x, y, z);
}
fn set_pipeline(l: This, p: This) {
    slot::<extern "system" fn(This, This)>(l, 0xc8)(l, p);
}
fn set_heaps(l: This, heaps: &[This]) {
    slot::<extern "system" fn(This, u32, *const This)>(l, 0x100)(
        l,
        heaps.len() as u32,
        heaps.as_ptr(),
    );
}
fn compute_table(l: This, root: u32, handle: u64) {
    slot::<extern "system" fn(This, u32, u64)>(l, 0x118)(l, root, handle);
}
fn compute_constants(l: This, root: u32, values: &[u32]) {
    slot::<extern "system" fn(This, u32, u32, *const u32, u32)>(l, 0x138)(
        l,
        root,
        values.len() as u32,
        values.as_ptr(),
        0,
    );
}
fn compute_srv(l: This, root: u32, address: u64) {
    slot::<extern "system" fn(This, u32, u64)>(l, 0x158)(l, root, address);
}
fn compute_uav(l: This, root: u32, address: u64) {
    slot::<extern "system" fn(This, u32, u64)>(l, 0x168)(l, root, address);
}

/// A fence at 0.
fn fence() -> This {
    let mut f: This = std::ptr::null();
    assert_eq!(
        crate::fence::create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f),
        S_OK
    );
    assert!(crate::fence::vk_of(f).is_some(), "a vk fence");
    f
}
fn completed(f: This) -> u64 {
    slot::<extern "system" fn(This) -> u64>(f, 0x40)(f)
}
fn queue_signal(q: This, f: This, value: u64) -> HRESULT {
    slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, 0x70)(q, f, value)
}

/// Executes `lists` on a new graphics queue and waits (10 s) for a title fence the queue
/// signals behind them.
fn run(lists: &[This]) {
    let (q, f) = (queue(0), fence());
    execute_lists(q, lists);
    assert_eq!(queue_signal(q, f, 1), S_OK);
    assert!(
        within(Duration::from_secs(10), || completed(f) == 1),
        "the lists ran and the fence reached 1"
    );
    for o in [f, q] {
        assert_eq!(release(o), 0);
    }
}

/// Arenas out of the pool: made less free ones. Waits (5 s) for the retire queue to bring
/// back what earlier submissions held, so the number is the lists alive now.
fn arenas_out(b: &Backend) -> usize {
    let out = || {
        let (made, free) = b.arenas.counts();
        made - free
    };
    let _ = within(Duration::from_secs(5), || out() == 0);
    out()
}

/// `PSO` of the `bias` shader (its translation primed under `name`).
fn bias_pso(name: &[u8]) -> This {
    prime_translation(
        "compute",
        name,
        translated(
            hex(CS_BIAS),
            vec![user(0, 3, RootType::Other(USER_VIEW_BIAS), 0)],
            vec![3],
            vec![2],
        ),
    );
    compute_pso(name)
}

// P5, vk-lead 12-02: a list made and recorded through the vtables (root constants, a table
// whose entry is a UAV in the title's descriptor heap, a root UAV) dispatches a compute PSO
// that writes into class A memory through both. Executed on a queue, a title fence behind it
// reaches its value, and the bytes the shader wrote are in the title's memory. The user
// data is the table's byte offset (heap slot 5 = 160) and the constants; VVL clean.
#[test]
fn gpu_vk_list_dispatches_with_constants_a_table_and_a_root_uav() {
    if !in_vk("gpu_vk_list_dispatches_with_constants_a_table_and_a_root_uav") {
        return;
    }
    backend();
    let base = title();
    let heap = make_heap(256, base);
    let (via_table, via_root) = (base + 0x20000, base + 0x30000);
    put_words(via_table, &[0xdead_beef; 64]);
    put_words(via_root, &[0xdead_beef; 64]);
    create_raw_uav(heap.handle(5), via_table as u64, 64);

    let container = b"p5 test container: table, constants and a root UAV".to_vec();
    prime_translation(
        "compute",
        &container,
        translated(
            hex(CS_TABLE),
            vec![
                user(0, 0, RootType::Constants, 0),
                user(1, 0, RootType::Constants, 1),
                user(2, 0, RootType::Constants, 2),
                user(4, 1, RootType::Table, 0),
            ],
            vec![],
            vec![2],
        ),
    );
    let pso = compute_pso(&container);
    let before = counts();
    let a = allocator();
    let l = new_list(a, std::ptr::null());
    set_pipeline(l, pso);
    set_heaps(l, &[heap.this]);
    compute_constants(l, 0, &[7, 100, 1000]);
    compute_table(l, 1, heap.handle(5));
    compute_uav(l, 2, via_root as u64);
    dispatch(l, 1, 1, 1);
    assert_eq!(close(l), S_OK);
    run(&[l]);

    let want_table: Vec<u32> = (0..64).map(|i| i * 7 + 100).collect();
    let want_root: Vec<u32> = (0..64).map(|i| 1000 + i).collect();
    assert_eq!(get_words(via_table, 64), want_table, "through the table");
    assert_eq!(get_words(via_root, 64), want_root, "through the root UAV");
    let after = counts();
    assert_eq!(after.dispatches - before.dispatches, 1);
    assert_eq!(after.executed - before.executed, 1);
    assert_eq!(after.skipped, before.skipped, "nothing skipped");
    assert_eq!(
        after.unset_args, before.unset_args,
        "every argument was set"
    );
    assert_eq!(after.outside_heaps, before.outside_heaps);
    assert_eq!(after.view_misses, before.view_misses);
    for o in [l, a, pso] {
        assert_eq!(release(o), 0);
    }
    drop(heap);
    vvl_clean();
}

/// The console program of the memory-path test (GFX10 words, one thread, wave32): the title
/// address comes in user SGPRs s0 (low dword) and s1 (high byte) and is copied to v[2:3];
/// `global_load_dword v1, v[2:3], off` reads the title dword there, `v1 += 1`, and
/// `global_store_dword v[2:3], v1, off offset:4` writes it 4 bytes on.
fn memory_path_program() -> victory_shader::native::NativeProgram {
    use victory_shader::native::{ComputeIo, NativeProgram, RootParam, StageIo};
    let words: [u32; 9] = [
        0x7E04_0200, // v_mov_b32 v2, s0
        0x7E06_0201, // v_mov_b32 v3, s1
        0xDC30_8000, // global_load_dword v1, v[2:3], off (saddr 125 = no SGPR base, GFX10)
        0x017D_0002,
        0xBF8C_0F70, // s_waitcnt vmcnt(0) lgkmcnt(15) expcnt(7)
        0x4A02_0281, // v_add_nc_u32 v1, 1, v1
        0xDC70_8004, // global_store_dword v[2:3], v1, off offset:4
        0x007D_0102,
        0xBF81_0000, // s_endpgm
    ];
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The host shader the translator makes of a console program: `emit::translate`'s steps
/// from the parsed program on, for a program that has no container of its own.
fn translate_native(native: &victory_shader::native::NativeProgram) -> HostShader {
    use victory_shader::{Container, emit, io, resource, spill, structure};
    let c = Container {
        digest: [0; 16],
        version: (0, 0),
        parts: Vec::new(),
    };
    let p = spill::build(native).expect("spill::build");
    let st = structure::structure(&p);
    let res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok())
        .expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let st = st.expect("structure");
    emit::emit(&c, native, &p, &st, &io, &res).expect("emit")
}

// vk-lead (memory path, 12-03): a translated compute shader that reads a title dword by its
// 40-bit address (`global_load`), adds 1 and stores it 4 bytes on (`global_store`), lowers to
// the memory directory (root SRV `SLOT_MEMORY`, fault list `SLOT_FAULTS`, the user word
// `USER_MEMORY_BASE`) and runs under vk: the title's bytes are read and written through the
// path, nothing is skipped, the calls are bound and VVL is clean.
#[test]
fn gpu_vk_a_shader_reads_and_writes_title_memory_by_address() {
    if !in_vk("gpu_vk_a_shader_reads_and_writes_title_memory_by_address") {
        return;
    }
    backend();
    let at = low_title() + 0x40000;
    let (lo, hi) = (at as u64 as u32, (at as u64 >> 32) as u32);
    assert!(hi < 256, "a 40-bit title address: {at:#x}");
    put_words(at, &[41, 0]);

    let host = translate_native(&memory_path_program());
    assert!(host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY));
    assert!(host.root_uavs.contains(&victory_shader::emit::SLOT_FAULTS));
    let container = b"memory path test container: a global load, +1, a global store".to_vec();
    prime_translation(
        "compute",
        &container,
        Translated {
            host,
            used: Vec::new(),
            stores: true,
        },
    );
    let pso = compute_pso(&container);
    let before = counts();
    let bound_before = crate::vk_mempath::counts()[0];
    let a = allocator();
    let l = new_list(a, std::ptr::null());
    set_pipeline(l, pso);
    compute_constants(l, 0, &[lo, hi]);
    dispatch(l, 1, 1, 1);
    assert_eq!(close(l), S_OK);
    run(&[l]);

    assert_eq!(get_words(at, 2), [41, 42], "read 41, wrote 42 at +4");
    let after = counts();
    assert_eq!(after.dispatches - before.dispatches, 1);
    assert_eq!(after.executed - before.executed, 1);
    assert_eq!(after.skipped, before.skipped, "nothing skipped");
    assert!(
        crate::vk_mempath::counts()[0] > bound_before,
        "the memory path's calls were bound"
    );
    for o in [l, a, pso] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// r1q (run 1134: a pixel shader's bound tables read "never written" at Draw; Neon 12-03:
// the title may write a table's records after the Draw that binds it, before the Execute,
// and H08's sync at Execute is what mirrors them). A table the mirror has not written at
// Draw is counted, never skipped or mirrored there; a record the title writes into its heap
// as raw bytes after the Draw is mirrored by the Execute's sync and the dispatch writes
// through it; an empty table's dispatch still runs (it reads a null).
#[test]
fn gpu_vk_a_table_written_after_the_draw_is_mirrored_by_the_executes_sync() {
    if !in_vk("gpu_vk_a_table_written_after_the_draw_is_mirrored_by_the_executes_sync") {
        return;
    }
    backend();
    let base = title();
    let heap = make_heap(256, base);
    assert_eq!(
        heap.start, base as u64,
        "the heap lies at its title address"
    );
    let (via_table, via_root) = (base + 0x20000, base + 0x30000);
    put_words(via_table, &[0xdead_beef; 64]);
    put_words(via_root, &[0xdead_beef; 64]);
    create_raw_uav(heap.handle(5), via_table as u64, 64);

    let container = b"r1q test container: a late table and an empty one".to_vec();
    prime_translation(
        "compute",
        &container,
        translated(
            hex(CS_TABLE),
            vec![
                user(0, 0, RootType::Constants, 0),
                user(1, 0, RootType::Constants, 1),
                user(2, 0, RootType::Constants, 2),
                user(4, 1, RootType::Table, 0),
            ],
            vec![],
            vec![2],
        ),
    );
    let pso = compute_pso(&container);
    let before = counts();
    let late_before = COUNTS[C::LateTables as usize].load(Relaxed);
    let a = allocator();
    let l = new_list(a, std::ptr::null());
    set_pipeline(l, pso);
    set_heaps(l, &[heap.this]);
    compute_constants(l, 0, &[7, 100, 1000]);
    compute_uav(l, 2, via_root as u64);
    compute_table(l, 1, heap.handle(41));
    dispatch(l, 1, 1, 1);
    compute_table(l, 1, heap.handle(100));
    dispatch(l, 1, 1, 1);
    assert_eq!(close(l), S_OK);
    assert!(crate::vkdesc::kind_at(41).is_none(), "not mirrored at Draw");
    // The title writes slot 41's record as raw bytes after the Draw, before the Execute.
    // SAFETY: both records lie inside the heap's 256 slots of title memory.
    unsafe {
        std::ptr::copy_nonoverlapping(
            heap.handle(5) as usize as *const u8,
            heap.handle(41) as usize as *mut u8,
            32,
        )
    };
    run(&[l]);

    let want_table: Vec<u32> = (0..64).map(|i| i * 7 + 100).collect();
    assert_eq!(
        get_words(via_table, 64),
        want_table,
        "through the slot written after the Draw, mirrored by the Execute's sync"
    );
    let after = counts();
    assert_eq!(after.dispatches - before.dispatches, 2);
    assert_eq!(after.skipped, before.skipped, "nothing is skipped at Draw");
    assert_eq!(
        COUNTS[C::LateTables as usize].load(Relaxed) - late_before,
        2,
        "both tables were looked up"
    );
    for o in [l, a, pso] {
        assert_eq!(release(o), 0);
    }
    drop(heap);
    vvl_clean();
}

// P5, vk-lead 12-02 (re-execution, rung 0 run 1113): a closed list runs again on every
// Execute until it is reset, reading the title's memory as it is then (the second run sees
// the new source); named twice in one call it runs twice; a Reset then a new recording runs;
// a list released unsubmitted, open or closed, one reset while closed, and one released
// while its executions are in flight, give their arena back (`CmdArenaPool::counts`). The
// old code refused the second Execute (dst kept the first source).
#[test]
fn gpu_vk_a_closed_list_runs_again_until_reset_and_gives_its_arena_back() {
    if !in_vk("gpu_vk_a_closed_list_runs_again_until_reset_and_gives_its_arena_back") {
        return;
    }
    let b = backend();
    let base = title();
    let (src, dst) = (base + 0x40000, base + 0x41000);
    put_words(src, &(0..32).map(|i| 0x500 + i).collect::<Vec<_>>());
    put_words(dst, &[0; 8]);
    let pso = bias_pso(b"p5 test container: bias (twice)");
    let a = allocator();
    let record = |l: This| {
        compute_srv(l, 3, src as u64);
        compute_uav(l, 2, dst as u64);
        dispatch(l, 1, 1, 1);
        assert_eq!(close(l), S_OK);
    };

    // Released unsubmitted, open then closed: the arena is back at once.
    assert_eq!(arenas_out(b), 0);
    let l = new_list(a, pso);
    assert_eq!(
        b.arenas.counts().0 - b.arenas.counts().1,
        1,
        "a recording holds one"
    );
    assert_eq!(release(l), 0);
    assert_eq!(
        arenas_out(b),
        0,
        "an open list released gives its arena back"
    );
    let l = new_list(a, pso);
    record(l);
    assert_eq!(
        b.arenas.counts().0 - b.arenas.counts().1,
        1,
        "a closed one still holds it"
    );
    assert_eq!(release(l), 0);
    assert_eq!(
        arenas_out(b),
        0,
        "a closed list released gives its arena back"
    );
    // Reset while closed: the old recording goes, a new one holds one arena.
    let l = new_list(a, pso);
    record(l);
    assert_eq!(reset(l, a, pso), S_OK);
    assert_eq!(
        b.arenas.counts().0 - b.arenas.counts().1,
        1,
        "the reset begins one"
    );
    assert_eq!(close(l), S_OK);
    assert_eq!(release(l), 0);
    assert_eq!(arenas_out(b), 0, "a reset closed list gave its arena back");

    // Executed: runs; executed again without a Reset it runs again (counted), reading
    // the source as it is now.
    let before = counts();
    let l = new_list(a, pso);
    record(l);
    run(&[l]);
    assert_eq!(
        get_words(dst, 8),
        (0..8).map(|i| 0x500 + i).collect::<Vec<_>>()
    );
    let n = counts();
    assert_eq!(
        (n.executed - before.executed, n.twice - before.twice),
        (1, 0)
    );
    put_words(src, &(0..32).map(|i| 0x900 + i).collect::<Vec<_>>());
    run(&[l]);
    assert_eq!(
        get_words(dst, 8),
        (0..8).map(|i| 0x900 + i).collect::<Vec<_>>(),
        "the second Execute ran the list again"
    );
    let n = counts();
    assert_eq!(
        (n.executed - before.executed, n.twice - before.twice),
        (2, 1)
    );
    assert_eq!(
        b.arenas.counts().0 - b.arenas.counts().1,
        1,
        "executed, the list still holds its one arena"
    );
    // The same list twice in one call: twice. Reset and record again first.
    put_words(dst, &[0; 8]);
    put_words(src, &(0..32).map(|i| 0x500 + i).collect::<Vec<_>>());
    assert_eq!(reset(l, a, pso), S_OK);
    record(l);
    run(&[l, l]);
    let n = counts();
    assert_eq!(
        (n.executed - before.executed, n.twice - before.twice),
        (4, 2),
        "a recorded list runs, and named twice in a call it runs twice"
    );
    assert_eq!(
        get_words(dst, 8),
        (0..8).map(|i| 0x500 + i).collect::<Vec<_>>()
    );
    // Released while executions are in flight: the arena comes back once they pass.
    let (q, f) = (queue(0), fence());
    execute_lists(q, &[l, l, l]);
    assert_eq!(queue_signal(q, f, 1), S_OK);
    assert_eq!(release(l), 0);
    assert!(within(Duration::from_secs(10), || completed(f) == 1));
    assert_eq!(
        arenas_out(b),
        0,
        "a list released in flight gives its arena back after its last execution"
    );
    for o in [f, q, a, pso] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// P5, vk-lead 12-02: `ViewBias` for root views at addresses ending in 4 and c (the RT
// builder's counters): the shader is given the view from the 16 bytes below the address
// and the bias (4, 12) as user data, and reads the dword the title's address names.
#[test]
fn gpu_vk_root_views_at_unaligned_addresses_get_their_bias() {
    if !in_vk("gpu_vk_root_views_at_unaligned_addresses_get_their_bias") {
        return;
    }
    backend();
    let base = title();
    let src = base + 0x50000;
    let (dst1, dst2) = (base + 0x51000, base + 0x52000);
    put_words(src, &(0..32).map(|i| 0x1000 + i).collect::<Vec<_>>());
    put_words(dst1, &[0xdead_beef; 8]);
    put_words(dst2, &[0xdead_beef; 8]);
    let pso = bias_pso(b"p5 test container: bias");
    let a = allocator();
    let l = new_list(a, pso);
    for (view, dst) in [(src + 4, dst1), (src + 0xc, dst2)] {
        compute_srv(l, 3, view as u64);
        compute_uav(l, 2, dst as u64);
        dispatch(l, 1, 1, 1);
    }
    assert_eq!(close(l), S_OK);
    run(&[l]);
    assert_eq!(
        get_words(dst1, 8),
        (0..8).map(|i| 0x1001 + i).collect::<Vec<_>>(),
        "a view at an address ending in 4"
    );
    assert_eq!(
        get_words(dst2, 8),
        (0..8).map(|i| 0x1003 + i).collect::<Vec<_>>(),
        "a view at an address ending in c"
    );
    for o in [l, a, pso] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// --- P5b: fixed state, targets and draws ---------------------------------------------------

// DXIL of a vertex and a pixel shader (SM 6.0), compiled once with the Windows SDK's dxc 1.9
// (`-T vs_6_0` and `-T ps_6_0`, entry `main`) from this source (ours, not a title's):
//
//   vs: cbuffer UserData : register(b0, space0) { uint4 ud; };
//       float4 main(uint id : SV_VertexID) : SV_Position
//       { float x = (id == 1) ? 3.0 : -1.0;
//         float y = (ud.x == 0) ? ((id == 2) ? 3.0 : -1.0) : ((id == 2) ? 2.0 : 0.0);
//         return float4(x, y, 0.0, 1.0); }
//   ps: cbuffer UserData : register(b0, space0) { uint4 ud; };
//       float4 main(float4 p : SV_Position) : SV_Target0
//       { return float4(asfloat(ud.x), asfloat(ud.y), asfloat(ud.z), asfloat(ud.w)); }
//
// The vertex shader's triangle covers all of clip space (`ud.x == 0`) or its top half (y from
// 0 to 1); no vertex buffer. The pixel shader writes the colour its user data holds.
/// 3460 bytes.
const VS_TRI: &str = "\
        44584243fe0bf73da5f98f9b27fa8901b867c5e901000000840d0000070000003c0000004c00000088000000c4000000\
        6c010000400700005c070000534649300800000001000000000000004953473134000000010000000800000000000000\
        2800000000000000060000000100000000000000010100000000000053565f5665727465784944004f53473134000000\
        01000000080000000000000028000000000000000100000003000000000000000f0000000000000053565f506f736974\
        696f6e0050535630a0000000340000000100000000000000000000000000000000000000ffffffff0100000001010001\
        01000000000000000000000000000000010000000100000018000000020000000000000000000000000000000d000000\
        0000000008000000006d61696e0000000100000000000000100000000000000000000000010041010100000000000000\
        0000000001004403030400000300000000000000000000000000000053544154cc05000060000100730100004458494c\
        0001000010000000b40500004243c0de210c00006a0100000b82200002000000130000000781239141c8044906103239\
        9201840c250508191e048b628014450242920b42a41032143808184b0a32528848901420434688a500193242e4480e90\
        9122c4504151818ce183e58a0429460651180000080000001b8ce0ffffffff074002a80d84f0ffffffff03206d3086ff\
        ffffff1f0009a800491800000300000013826042204c080600000000892000002000000032224809206485049322a484\
        049322e384a19014124c8a8c0b84a44c10602300250014e608c0608e0029c6186390416506a018608c410ea1a386cb9f\
        b087907c6ea38a95987ce4b61131c61844ee192e7fc21e42f243a019160205ab106ab0416d8e2028061b648c47702060\
        1881180e712522ea800940c1249a03638e001400131472c08774608736688779680372c0870daf500e6dd00e7a500e6d\
        000f7a300772a0077320076d900e71a0077320076d900e78a0077320076d900e7160077a300772d006e9300772a00773\
        20076d900e7640077a600774d006e6100776a0077320076d600e7320077a300772d006e6600774a0077640076de00e78\
        a0077160077a300772a007764007439e0008000000000000000000863c05100001000000000000000c79102000040000\
        000000000018f23440000c0000000000000030e48180001800000000000000200b0400000f000000321e981419114c90\
        8c092647c604431a253002500c055206e5500aa55108e55122444aa10446004aa20c0a816e21509d01203bd6101003d1\
        1900000079180000780000001a034c90460213448f0c6feced4d0c24c625c745c60646c625e606044526864c06c7ec46\
        e6266543104c1086628230181b8481d820100405bbb909c2706c180e849820541791aab93239a230bab009c2806c4008\
        65218881013604cd0602001c6082406514eac82608433241189409c2b04c1006668230341b1024928889aaac0d02736d\
        1808089b2008c00660c3406cdb8680db300c5a3741b0b00dc147a22d2ccd8dcb94d59755991c5d195e12d10481802608\
        44b42120260884b44190860d0b21066340066560060319106670061b0234e03265f505f536974697f6e6364120a60902\
        414d10886a8230381b04c90d362c841aac011b94411b0c6d4098c11b6c08e060c3900671004c102e6b8340ccc186420b\
        033978e8808619db5b18dd1c8b34b739bab909c2f0904873a39ba3319776f6c54646632eedec6b8e6e836207c31de041\
        1e487a30ec8155858dcdaecd258daccc8d6e4a105421c373b12b939b4b7b739b12104dc8f05cecc2d8eccae4a604451d\
        323c9739b430b232b9a637b232b6290152860ccf45ae6ceead4e6eac6c6e4ae05422c373a1cb832b0b72737ba30ba34b\
        7b739b9b22605d1d323c17bbb4b2bb24b229ba30bab229c157870ccfa5cc8d4e2e0fea2dcd8d6e6e4a40075dc8f05cc6\
        deeadce8cae4e6a6047b0000791800004c0000003308801cc4e11c6614013d88433884c38c4280077978077398710ce6\
        000fed100ef4800e330c421ec2c11dcea11c6630053d88433884831bcc033dc8433d8c033dcc788c7470077b08077948\
        877070077a700376788770208719cc110eec900ee1300f6e300fe3f00ef0500e3310c41dde211cd8211dc2611e663089\
        3bbc833bd04339b4033cbc833c84033bccf0147660077b680737688772680737808770908770600776280776f8057678\
        877780875f08877118877298877998812ceef00eeee00ef5c00eec300362c8a11ce4a11ccca11ce4a11cdc611cca211c\
        c4811dca6106d6904339c84339984339c84339b8c33894433888033b94c32fbc833cfc823bd4033bb0c30cc421077c70\
        037a288776808719d1430ef8e006e4200ee7e006f6100ef2c00ee1900fef500ff4000000712000001400000036b00d97\
        ef3cbe1050454144a5030c25610002e623b76d04d270f9cee30b11014c440834c34258c0345cbef3f88b030c62f35093\
        8fdcb60954c3e53b8f2f4d4e44a0d4f450935fdcb601100c8034000000000000484153481400000000000000c5dd6ed0\
        5b5fbc692d1b1ebfddc3bd2c4458494c2006000060000100880100004458494c0001000010000000080600004243c0de\
        210c00007f0100000b82200002000000130000000781239141c80449061032399201840c250508191e048b6280144502\
        42920b42a41032143808184b0a32528848901420434688a500193242e4480e909122c4504151818ce183e58a04294606\
        51180000080000001b8ce0ffffffff074002a80d84f0ffffffff03206d3086ffffffff1f0009a8004918000003000000\
        13826042204c080600000000892000002100000032224809206485049322a484049322e384a19014124c8a8c0b84a44c\
        10642300250014e608c0608e0029c6186390416506a018608c410ea1a386cb9fb087907c6ea38a95987ce4b61131c618\
        44ee192e7fc21e42f243a019160205ab106ab0416d8e2028061b648c477020601881180e712522ea800940c1249a0363\
        8e00148600000000131472c08774608736688779680372c0870daf500e6dd00e7a500e6d000f7a300772a0077320076d\
        900e71a0077320076d900e78a0077320076d900e7160077a300772d006e9300772a0077320076d900e7640077a600774\
        d006e6100776a0077320076d600e7320077a300772d006e6600774a0077640076de00e78a0077160077a300772a00776\
        4007439e0000000000000000000000863c05100001000000000000000c79102000040000000000000018f23440000c00\
        00000000000030e48180001800000000000000200b0400000d000000321e981419114c908c092647c604431a25300250\
        12c5502065501e444aa10446004aa20c0a816e21901d6b088881ea0c0000000079180000520000001a034c9046021344\
        8f0c6feced4d0c24c625c745c60646c625e606044526864c06c7ec46e6266543104c1086628230181b848198200cc706\
        613028d8cd4d100664c38024c404a1a2084c10866403422c0c410c0db02170361000f00013046bda104413040120d116\
        96e6c665caeacbaa4c8eae0c2f89688240301304a2d910101304c299200cca06411b362c44655d58365c44b66d08382e\
        53565f506f736974696f6e1304e2992010d00481882608c3b241d0c460c342781f186061308401918dc186800c360c5d\
        190013844bda201067b0a198283380d0a00a1b9b5d9b4b1a59991bdd9420a84286e76257263797f6e63625209a90e1b9\
        d885b1d995c94d098c3a64782e7368616465724d6f64656c5382a40c199e8b5cd9dc5b9ddc58d9dc94e0a94386e76297\
        567697443645174657362588ea90e1b994b9d1c9e541bda5b9d1cd4d09d00000791800004c0000003308801cc4e11c66\
        14013d88433884c38c4280077978077398710ce6000fed100ef4800e330c421ec2c11dcea11c6630053d88433884831b\
        cc033dc8433d8c033dcc788c7470077b08077948877070077a700376788770208719cc110eec900ee1300f6e300fe3f0\
        0ef0500e3310c41dde211cd8211dc2611e6630893bbc833bd04339b4033cbc833c84033bccf0147660077b6807376887\
        72680737808770908770600776280776f8057678877780875f08877118877298877998812ceef00eeee00ef5c00eec30\
        0362c8a11ce4a11ccca11ce4a11cdc611cca211cc4811dca6106d6904339c84339984339c84339b8c33894433888033b\
        94c32fbc833cfc823bd4033bb0c30cc421077c70037a288776808719d1430ef8e006e4200ee7e006f6100ef2c00ee190\
        0fef500ff4000000712000001400000036b00d97ef3cbe1050454144a5030c25610002e623b76d04d270f9cee30b1101\
        4c440834c34258c0345cbef3f88b030c62f350938fdcb60954c3e53b8f2f4d4e44a0d4f450935fdcb601100c80340000\
        612000003a0000001304412c1000000014000000344aa1e40a6106a0ec8a804811d01b01a0334600822088ffc208c018\
        01088220fe8d11802008926040788c0004411004411004459018230041100441100441fe5fc608401004411004411004\
        891100002306090082600085c1a37c5f3262900020080645193c6000069833dc108801184c37204b306270002008068d\
        1940c4188c2604c0704350066030dc60486030ddc02cc174c3a208d30d42405c706ec4200140100c9037e0d6600dc620\
        19314800100403e40db83558033208460c120004c10079036e0dd6c09a460c120004c10079036e0dd6200c2404000000\
        00000000\
    ";

/// 3180 bytes.
const PS_COLOR: &str = "\
        44584243a5899884f318d440fc43056c5b4728be010000006c0c0000070000003c0000004c00000088000000c4000000\
        6c010000dc060000f8060000534649300800000000000000000000004953473134000000010000000800000000000000\
        28000000000000000100000003000000000000000f0000000000000053565f506f736974696f6e004f53473134000000\
        01000000080000000000000028000000000000004000000003000000000000000f0000000000000053565f5461726765\
        7400000050535630a0000000340000000000000000000000000000000000000000000000ffffffff0000000001010001\
        01000000000000000000000000000000010000000100000018000000020000000000000000000000000000000d000000\
        0000000008000000006d61696e0000000100000000000000100000000000000000000000010044030304000000000000\
        000000000100441003000000000000000000000000000000000000005354415468050000600000005a0100004458494c\
        0001000010000000500500004243c0de210c0000510100000b82200002000000130000000781239141c8044906103239\
        9201840c250508191e048b628014450242920b42a41032143808184b0a32528848901420434688a500193242e4480e90\
        9122c4504151818ce183e58a0429460651180000060000001b88e0ffffffff0740da6008ffffffff3f00125001000000\
        49180000020000001382604220000000892000001e00000032224809206485049322a484049322e384a19014124c8a8c\
        0b84a44c10542300250014e608c0608e009901280618639042e6a8e1f227ec21249fdba86225261fb96d448c3106917b\
        86cb9fb08790fc1068868540412a041a6ad09a23088aa10619a3911b0818462086435c89883a6002501049a6c1000000\
        131472c08774608736688779680372c0870daf500e6dd00e7a500e6d000f7a300772a0077320076d900e71a007732007\
        6d900e78a0077320076d900e7160077a300772d006e9300772a0077320076d900e7640077a600774d006e6100776a007\
        7320076d600e7320077a300772d006e6600774a0077640076de00e78a0077160077a300772a007764007439e00080000\
        00000000000000863c06100001000000000000000c79162000040000000000000018f238400008000000000000009005\
        020000000e000000321e981419114c908c092647c604431a253002500c055206e5500aa55108e541a424caa01046000a\
        84e40c00cd1900a26319040100000000791800006c0000001a034c90460213448f0c6feced4d0c24c625c745c60646c6\
        25e606044526864c06c7ec46e6266543104c1006628230141b8481d820100405b8b909c2606c180e8498204c1491aab9\
        3239a230bab009c2706c400865218881013604cd0602001c6082204d14eac82608033241189209c2a04c108665823030\
        1b1024928889aaac0d02736d1808089b2008c00660c3406cdb8680db300c5a3741a0aa0dc147a22d2ccd8dcb94d517d4\
        db5c1a5dda9bdb0481702608c4b32120260804344120a20d0b210663400665600683191067006c08d080c994d5175598\
        dc5919dd048190260843b34190d860c342a8c118ac41199cc16006c419b4c186c00d360c69f006c086420b0338780016\
        696e73747334e6d2cebee6e8361072c0067360556163b36b7349232b73a39b120455c8f05ceccae4e6d2dedca6044413\
        323c17bb3036bb32b9294151870ccf650e2d8cac4caee98dac8c6d4a809421c373912b9b7bab931b2b9b9b123895c8f0\
        5ce8f2e0ca82dcdcdee8c2e8d2dedce6a6085857870ccfc52eadec2e896c8a2e8cae6c4af0d521c3732973a393cb837a\
        4b73a39b9b12c04117323c97b1b73a37ba32b9b929c11c00791800004c0000003308801cc4e11c6614013d88433884c3\
        8c4280077978077398710ce6000fed100ef4800e330c421ec2c11dcea11c6630053d88433884831bcc033dc8433d8c03\
        3dcc788c7470077b08077948877070077a700376788770208719cc110eec900ee1300f6e300fe3f00ef0500e3310c41d\
        de211cd8211dc2611e6630893bbc833bd04339b4033cbc833c84033bccf0147660077b68073768877268073780877090\
        8770600776280776f8057678877780875f08877118877298877998812ceef00eeee00ef5c00eec300362c8a11ce4a11c\
        cca11ce4a11cdc611cca211cc4811dca6106d6904339c84339984339c84339b8c33894433888033b94c32fbc833cfc82\
        3bd4033bb0c30cc421077c70037a288776808719d1430ef8e006e4200ee7e006f6100ef2c00ee1900fef500ff4000000\
        712000001000000026b00d97ef3cbe1050454144a5030c25610002e623b76d03d270f9cee30b11014c440834c3425840\
        355cbef3f8d2e444044a4d0f35f9c56d1b00c10048030000000000004841534814000000000000005c8971a5eb7e373c\
        5a754ac3e4b23cd24458494c6c050000600000005b0100004458494c0001000010000000540500004243c0de210c0000\
        520100000b82200002000000130000000781239141c80449061032399201840c250508191e048b628014450242920b42\
        a41032143808184b0a32528848901420434688a500193242e4480e909122c4504151818ce183e58a0429460651180000\
        060000001b88e0ffffffff0740da6008ffffffff3f001250010000004918000002000000138260422000000089200000\
        1e00000032224809206485049322a484049322e384a19014124c8a8c0b84a44c10542300250014e608c0608e00990128\
        0618639042e6a8e1f227ec21249fdba86225261fb96d448c3106917b86cb9fb08790fc1068868540412a041a6ad09a23\
        088aa10619a3911b0818462086435c89883a6002501049a6c1000000131472c08774608736688779680372c0870daf50\
        0e6dd00e7a500e6d000f7a300772a0077320076d900e71a0077320076d900e78a0077320076d900e7160077a300772d0\
        06e9300772a0077320076d900e7640077a600774d006e6100776a0077320076d600e7320077a300772d006e6600774a0\
        077640076de00e78a0077160077a300772a007764007439e0000000000000000000000863c0610000100000000000000\
        0c79162000040000000000000018f238400008000000000000009005020000000c000000321e981419114c908c092647\
        c604431a2530025012c5502065501e444aa20c0a6104a04068ce00101dcb200800000000791800004d0000001a034c90\
        460213448f0c6feced4d0c24c625c745c60646c625e606044526864c06c7ec46e6266543104c1006628230141b848198\
        200cc606613028c0cd4d108663c38024c4046182084c10066403422c0c410c0db02170361000f00013042ada10441304\
        0120d11696e6c665caea0bea6d2e8d2eedcd6d82402c130482d910101304a2992010ce8685a8ac0bcb868cd0800dc1c6\
        64caea8b2a4ceeac8c6e82403c13842199200cca06e103830d0bd1591ea60d19a185c186400c360cdc18001b8a892203\
        08a8c2c666d7e6924656e646372508aa90e1b9d895c9cda5bdb94d09882664782e76616c7665725302a30e199ecb1c5a\
        1859995cd31b5919db9420294386e7225736f75627375636372578ea90e1b9d8a595dd25914dd185d1954d09a23a6478\
        2e656e747279506f696e747353023200791800004c0000003308801cc4e11c6614013d88433884c38c42800779780773\
        98710ce6000fed100ef4800e330c421ec2c11dcea11c6630053d88433884831bcc033dc8433d8c033dcc788c7470077b\
        08077948877070077a700376788770208719cc110eec900ee1300f6e300fe3f00ef0500e3310c41dde211cd8211dc261\
        1e6630893bbc833bd04339b4033cbc833c84033bccf0147660077b680737688772680737808770908770600776280776\
        f8057678877780875f08877118877298877998812ceef00eeee00ef5c00eec300362c8a11ce4a11ccca11ce4a11cdc61\
        1cca211cc4811dca6106d6904339c84339984339c84339b8c33894433888033b94c32fbc833cfc823bd4033bb0c30cc4\
        21077c70037a288776808719d1430ef8e006e4200ee7e006f6100ef2c00ee1900fef500ff40000007120000010000000\
        26b00d97ef3cbe1050454144a5030c25610002e623b76d03d270f9cee30b11014c440834c3425840355cbef3f8d2e444\
        044a4d0f35f9c56d1b00c1004803000061200000200000001304412c1000000004000000344aa1e4ca8e48119400b511\
        00000000230609008260e054c5304dc188c1018020182c571150a309017041d9d18421b8a0ec6842215c507634e1182e\
        283b6290002008064618405d471d230609008260608401d4754c316290002008064618405dd70c230609008260608401\
        d47556800000000000000000\
    ";

// P5, vk-lead 12-02: a D3D12 viewport is given to Vulkan with a negative height (y = top +
// height), the depth range as given; a scissor rectangle is an offset and an extent (empty
// for an empty or inverted one).
#[test]
fn vk_cpu_viewports_have_a_negative_height_and_scissors_are_rectangles() {
    let v = viewport(&D3D12_VIEWPORT {
        TopLeftX: 10.0,
        TopLeftY: 20.0,
        Width: 640.0,
        Height: 360.0,
        MinDepth: 0.25,
        MaxDepth: 0.75,
    });
    assert_eq!(
        (v.x, v.y, v.width, v.height, v.min_depth, v.max_depth),
        (10.0, 380.0, 640.0, -360.0, 0.25, 0.75)
    );
    let s = scissor(&RECT {
        left: 1,
        top: 2,
        right: 11,
        bottom: 5,
    });
    assert_eq!(
        (s.offset.x, s.offset.y, s.extent.width, s.extent.height),
        (1, 2, 10, 3)
    );
    let empty = scissor(&RECT {
        left: 9,
        top: 9,
        right: 3,
        bottom: 9,
    });
    assert_eq!((empty.extent.width, empty.extent.height), (0, 0));
}

// P5, vk-lead 12-02: the title's topologies map to Vulkan's; the console's rectangle list is
// drawn as triangles by the pipeline's rectangle stage; fans, line loops, quads, quad strips,
// patches and a topology never set are refused (skipped with a count).
#[test]
fn vk_cpu_topologies_map_and_the_unsupported_are_refused() {
    use vk::PrimitiveTopology as T;
    assert_eq!(vk_topology(1), Some(T::POINT_LIST));
    assert_eq!(vk_topology(2), Some(T::LINE_LIST));
    assert_eq!(vk_topology(3), Some(T::LINE_STRIP));
    assert_eq!(vk_topology(4), Some(T::TRIANGLE_LIST));
    assert_eq!(vk_topology(5), Some(T::TRIANGLE_STRIP));
    assert_eq!(vk_topology(12), Some(T::TRIANGLE_LIST_WITH_ADJACENCY));
    assert_eq!(vk_topology(RECTANGLES), Some(T::TRIANGLE_LIST));
    // The console's fan (6), line loop (18), quads (19), quad strip (20); a patch list; none.
    for t in [6, 18, 19, 20, 33, 0] {
        assert_eq!(vk_topology(t), None, "topology {t}");
    }
}

// P5, vk-lead 12-02: the slice of a texture a render target or depth view covers, from the
// title's description words (D3D12_RENDER_TARGET_VIEW_DESC / D3D12_DEPTH_STENCIL_VIEW_DESC).
#[test]
fn vk_cpu_target_view_slices_follow_the_d3d12_descriptions() {
    let s = |mip, first, layers, array| Slice {
        mip,
        first,
        layers,
        array,
    };
    // Render targets: 2-D (a mip), 2-D array (mip, first, size), multisampled array (first,
    // size), 3-D (mip, first slice, count), the multisampled and unknown ones (the whole).
    assert_eq!(rtv_slice(&[28, 4, 3, 0, 0, 0]), s(3, 0, 1, false));
    assert_eq!(rtv_slice(&[28, 5, 1, 2, 3, 0]), s(1, 2, 3, true));
    assert_eq!(rtv_slice(&[28, 7, 4, 2, 0, 0]), s(0, 4, 2, true));
    assert_eq!(rtv_slice(&[28, 8, 2, 5, 7, 0]), s(2, 5, 7, true));
    assert_eq!(rtv_slice(&[28, 6, 0, 0, 0, 0]), s(0, 0, 1, false));
    assert_eq!(rtv_slice(&[28, 0, 9, 9, 9, 9]), s(0, 0, 1, false));
    // Depth views have their flags before the fields.
    assert_eq!(dsv_slice(&[45, 3, 0, 2, 0, 0]), s(2, 0, 1, false));
    assert_eq!(dsv_slice(&[45, 4, 0, 1, 2, 3]), s(1, 2, 3, true));
    assert_eq!(dsv_slice(&[45, 6, 0, 3, 2, 0]), s(0, 3, 2, true));
    assert_eq!(dsv_slice(&[45, 5, 0, 7, 7, 7]), s(0, 0, 1, false));
}

// --- P5b on the card ------------------------------------------------------------------------

fn put(buf: &mut [u8], at: usize, v: u32) {
    buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

fn words(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A stream of subobjects, each `(type, offset of its data, data)` in a slot of the size
/// the title's streams give it.
fn stream_of(subs: &[(u32, usize, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (kind, at, data) in subs {
        let (len, _) = crate::pipeline::subobject(*kind).expect("a sized subobject");
        let mut s = vec![0u8; len];
        s[..4].copy_from_slice(&kind.to_le_bytes());
        s[*at..*at + data.len()].copy_from_slice(data);
        out.extend(s);
    }
    out
}

/// A shader subobject's data: the bytecode's pointer and size.
fn bytecode(code: &[u8]) -> Vec<u8> {
    let mut d = (code.as_ptr() as u64).to_le_bytes().to_vec();
    d.extend((code.len() as u64).to_le_bytes());
    d
}

/// D3D12_BLEND_DESC with the defaults in all eight targets (blending off, all channels).
fn blend_default() -> Vec<u8> {
    let mut b = vec![0u8; 328];
    for i in 0..8 {
        let at = 8 + i * 40;
        for (field, v) in [(8, 2), (12, 1), (16, 1), (20, 2), (24, 1), (28, 1), (32, 4)] {
            put(&mut b, at + field, v);
        }
        b[at + 36] = 0xf;
    }
    b
}

/// D3D12_DEPTH_STENCIL_DESC1 with the depth and stencil tests off.
fn depth_off() -> Vec<u8> {
    let mut b = vec![0u8; 56];
    put(&mut b, 8, 4);
    b[16] = 0xff;
    b[17] = 0xff;
    for face in 0..2 {
        for (k, v) in [1u32, 1, 1, 8].into_iter().enumerate() {
            put(&mut b, 20 + face * 16 + k * 4, v);
        }
    }
    b
}

/// The translation of a stage of `dxil` whose user data are root constants: `user_data`
/// is `(root slot, dword)` per user-data word, in order.
fn translated_stage(stage: HwStage, dxil: Vec<u8>, user_data: &[(u8, u32)]) -> Translated {
    Translated {
        host: HostShader {
            stage,
            dxil,
            user_data: user_data
                .iter()
                .enumerate()
                .map(|(i, &(slot, dword))| user(i as u32, slot, RootType::Constants, dword))
                .collect(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            record_srvs: Vec::new(),
            half_views: Vec::new(),
        },
        used: Vec::new(),
        stores: true,
    }
}

/// The graphics pipeline the title makes of the triangle shaders: no culling, no depth,
/// no blending, a triangle list declared into one RGBA8 target. Root constants: slot 0
/// is the vertex shader's `ud.x` (0: covers all, 1: the top half), slot 1 the pixel
/// shader's colour (four floats as bits).
fn triangle_pso(tag: &str) -> This {
    triangle_pso_into(tag, 1)
}

/// [`triangle_pso`] declared into `count` targets (0: none, a pipeline that only
/// writes UAVs as far as the targets go).
fn triangle_pso_into(tag: &str, count: u32) -> This {
    let vs = format!("p5 test container: triangle vertex {tag}").into_bytes();
    let ps = format!("p5 test container: triangle pixel {tag}").into_bytes();
    prime_translation(
        "vertex",
        &vs,
        translated_stage(HwStage::Vs, hex(VS_TRI), &[(0, 0)]),
    );
    prime_translation(
        "pixel",
        &ps,
        translated_stage(
            HwStage::Ps,
            hex(PS_COLOR),
            &[(1, 0), (1, 1), (1, 2), (1, 3)],
        ),
    );
    let raster = words(&[3, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0]);
    let mut targets = words(&[28, 0, 0, 0, 0, 0, 0, 0]);
    targets.extend(count.to_le_bytes());
    let stream = stream_of(&[
        (1, 8, bytecode(&vs)),
        (2, 8, bytecode(&ps)),
        (8, 4, blend_default()),
        (9, 4, u32::MAX.to_le_bytes().to_vec()),
        (10, 4, raster),
        (21, 4, depth_off()),
        (14, 4, 3u32.to_le_bytes().to_vec()),
        (15, 4, targets),
        (16, 4, 0u32.to_le_bytes().to_vec()),
        (17, 4, words(&[1, 0])),
    ]);
    let desc = StreamDesc {
        size: stream.len(),
        stream: stream.as_ptr(),
    };
    let mut p: This = std::ptr::null();
    assert_eq!(
        create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
        S_OK
    );
    p
}

/// A committed 64 x 64 render target texture of DXGI `format` (the title's
/// `CreateCommittedResource`, the description's words).
fn render_target(format: u32) -> This {
    let heap: [u32; 5] = [1, 0, 0, 0, 0];
    let mut desc = [0u32; 14];
    desc[0] = 3; // 2-D
    desc[4] = 64; // width (low word of 64 bits)
    desc[6] = 64; // height
    desc[7] = 1 | 1 << 16; // one slice, one mip
    desc[8] = format;
    desc[9] = 1; // samples
    desc[12] = 1; // allow render target
    let mut out: This = std::ptr::null();
    let create = slot::<
        extern "system" fn(
            This,
            *const [u32; 5],
            u32,
            *const [u32; 14],
            u32,
            *const u8,
            *const Iid,
            *mut This,
        ) -> HRESULT,
    >(dev(), 0xd8);
    assert_eq!(
        create(
            dev(),
            &heap,
            0,
            &desc,
            0,
            std::ptr::null(),
            &crate::resource::PAGEABLE_IIDS[0],
            &mut out
        ),
        S_OK
    );
    out
}

/// `CreateRenderTargetView` of `resource` at a descriptor slot of ours (`words`: the
/// description, none: the whole texture in its own format); returns the slot's handle.
fn make_rtv(resource: This, words: Option<[u32; 6]>, slot_memory: &mut Vec<u8>) -> u64 {
    slot_memory.resize(256, 0);
    let handle = slot_memory.as_mut_ptr() as u64;
    slot::<extern "system" fn(This, This, *const [u32; 6], u64)>(dev(), 0xa0)(
        dev(),
        resource,
        words.as_ref().map_or(std::ptr::null(), std::ptr::from_ref),
        handle,
    );
    handle
}

fn set_targets(l: This, handle: &u64) {
    slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(l, 0x190)(
        l,
        1,
        handle,
        0,
        std::ptr::null(),
    );
}
fn set_topology(l: This, topology: u32) {
    slot::<extern "system" fn(This, u32)>(l, 0xa0)(l, topology);
}
fn set_viewport(l: This, v: [f32; 6]) {
    slot::<extern "system" fn(This, u32, *const [f32; 6])>(l, 0xa8)(l, 1, &v);
}
fn set_scissor(l: This, r: [i32; 4]) {
    slot::<extern "system" fn(This, u32, *const [i32; 4])>(l, 0xb0)(l, 1, &r);
}
fn graphics_constants(l: This, root: u32, values: &[u32]) {
    slot::<extern "system" fn(This, u32, u32, *const u32, u32)>(l, 0x140)(
        l,
        root,
        values.len() as u32,
        values.as_ptr(),
        0,
    );
}
fn draw(l: This, vertices: u32) {
    slot::<extern "system" fn(This, u32, u32, u32, u32)>(l, 0x60)(l, vertices, 1, 0, 0);
}

/// The colour as the pixel shader's user data.
fn color(r: f32, g: f32, b: f32, a: f32) -> [u32; 4] {
    [r.to_bits(), g.to_bits(), b.to_bits(), a.to_bits()]
}

/// Draws into the bound target: a triangle over all of it in `under`, then one over its
/// top half in `over`.
fn two_triangles(l: This, under: [u32; 4], over: [u32; 4]) {
    for (variant, colour) in [(0, under), (1, over)] {
        graphics_constants(l, 0, &[variant]);
        graphics_constants(l, 1, &colour);
        draw(l, 3);
    }
}

/// The 64 x 64 texels of `resource`'s vk texture, read back by a copy once the card is
/// idle (the images rest in GENERAL).
fn read_back(b: &Backend, resource: This) -> Vec<u8> {
    let vt = crate::vk_tex::global()
        .lookup(&TexKey::Resource(resource as usize))
        .expect("the resource has its vk texture");
    let image = vt.texture().image;
    let dev = &b.dev;
    let len = 64 * 64 * 4;
    let back = dev
        .buffer(
            len,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .expect("a readback buffer");
    dev.once(|cb| {
        let region = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: 64,
                height: 64,
                depth: 1,
            })];
        // SAFETY: both live until the wait inside `once`; the image has TRANSFER_SRC.
        unsafe {
            dev.device.cmd_copy_image_to_buffer(
                cb,
                image,
                vk::ImageLayout::GENERAL,
                back.buffer,
                &region,
            )
        };
        dev.host_read_barrier(cb);
    })
    .expect("the copy runs (10 s limit)");
    let out: Vec<u8> = back.words().iter().flat_map(|w| w.to_le_bytes()).collect();
    dev.free(&back);
    out
}

/// The four bytes of texel (`x`, `y`).
fn texel(image: &[u8], x: usize, y: usize) -> [u8; 4] {
    let at = (y * 64 + x) * 4;
    [image[at], image[at + 1], image[at + 2], image[at + 3]]
}

// P5, vk-lead 12-02: a list made through the vtables draws into a P2b texture (a render
// target view of a committed texture, made on first use). A triangle over all of clip space
// in red, then one over the top half in green; read back by a copy, the top 32 rows are
// green and the bottom 32 red (the orientation: the title's clip y up is the image's
// row 0, by the viewport's negative height). VVL clean.
#[test]
fn gpu_vk_a_triangle_into_a_render_target_lands_in_the_right_rows() {
    if !in_vk("gpu_vk_a_triangle_into_a_render_target_lands_in_the_right_rows") {
        return;
    }
    let b = backend();
    let (rt, mut rtv_memory) = (render_target(28), Vec::new());
    let handle = make_rtv(rt, Some([28, 4, 0, 0, 0, 0]), &mut rtv_memory);
    let pso = triangle_pso("rows");
    let a = allocator();
    let l = new_list(a, pso);
    let before = counts();
    set_targets(l, &handle);
    set_viewport(l, [0.0, 0.0, 64.0, 64.0, 0.0, 1.0]);
    set_scissor(l, [0, 0, 64, 64]);
    set_topology(l, 4);
    set_pipeline(l, pso);
    two_triangles(l, color(1.0, 0.0, 0.0, 1.0), color(0.0, 1.0, 0.0, 1.0));
    assert_eq!(close(l), S_OK);
    run(&[l]);
    let image = read_back(b, rt);
    let (red, green) = ([255, 0, 0, 255], [0, 255, 0, 255]);
    for x in [0, 8, 31, 32, 56, 63] {
        for y in [0, 8, 31] {
            assert_eq!(texel(&image, x, y), green, "the top half at ({x}, {y})");
        }
        for y in [32, 40, 63] {
            assert_eq!(texel(&image, x, y), red, "the bottom half at ({x}, {y})");
        }
    }
    let after = counts();
    assert_eq!(after.draws - before.draws, 2);
    assert_eq!(after.skipped, before.skipped, "nothing skipped");
    assert_eq!(after.target_failures, before.target_failures);
    for o in [l, a, pso, rt] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// r1z3 (runs 1156, 1157: four draws at the scene load with pipelines of no target and no
// depth were skipped, and the title then read GPU output that was never written): a draw
// with nothing bound whose pipeline declares no target runs, in a pass with no
// attachments (VVL clean), and is counted; nothing is skipped.
#[test]
fn gpu_vk_a_draw_with_no_targets_runs_when_its_pipeline_wants_none() {
    if !in_vk("gpu_vk_a_draw_with_no_targets_runs_when_its_pipeline_wants_none") {
        return;
    }
    let pso = triangle_pso_into("no targets", 0);
    let a = allocator();
    let l = new_list(a, pso);
    let before = counts();
    let none_before = COUNTS[C::NoAttachmentDraws as usize].load(Relaxed);
    set_viewport(l, [0.0, 0.0, 64.0, 64.0, 0.0, 1.0]);
    set_scissor(l, [0, 0, 64, 64]);
    set_topology(l, 4);
    set_pipeline(l, pso);
    two_triangles(l, color(1.0, 0.0, 0.0, 1.0), color(0.0, 1.0, 0.0, 1.0));
    assert_eq!(close(l), S_OK);
    run(&[l]);
    let after = counts();
    assert_eq!(after.draws - before.draws, 2);
    assert_eq!(after.skipped, before.skipped, "nothing skipped");
    assert_eq!(
        COUNTS[C::NoAttachmentDraws as usize].load(Relaxed) - none_before,
        2
    );
    for o in [l, a, pso] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// P5, vk-lead 12-02: one PSO drawn into two sets of target formats (RGBA8 and BGRA8) asks
// the compile pool for two pipelines (P4's cache: a repeat of a set asks for none) and the
// pixels are right in both: red is [255, 0, 0, 255] in memory in the first and
// [0, 0, 255, 255] in the second.
#[test]
fn gpu_vk_one_pso_into_two_format_sets_makes_two_pipelines() {
    if !in_vk("gpu_vk_one_pso_into_two_format_sets_makes_two_pipelines") {
        return;
    }
    let b = backend();
    let (rgba, bgra) = (render_target(28), render_target(87));
    let (mut m0, mut m1) = (Vec::new(), Vec::new());
    // One described, one not (the whole texture in its own format).
    let (h0, h1) = (
        make_rtv(rgba, Some([28, 4, 0, 0, 0, 0]), &mut m0),
        make_rtv(bgra, None, &mut m1),
    );
    let pso = triangle_pso("formats");
    let asks = || crate::pipeline::vk_of(pso).expect("a vk PSO").pool_asks();
    assert_eq!(asks(), 0, "no pipeline before a draw");
    let a = allocator();
    let l = new_list(a, pso);
    set_viewport(l, [0.0, 0.0, 64.0, 64.0, 0.0, 1.0]);
    set_scissor(l, [0, 0, 64, 64]);
    set_topology(l, 4);
    set_pipeline(l, pso);
    let (red, blue) = (color(1.0, 0.0, 0.0, 1.0), color(0.0, 0.0, 1.0, 1.0));
    set_targets(l, &h0);
    two_triangles(l, red, blue);
    assert_eq!(asks(), 1, "the first set asked once");
    set_targets(l, &h1);
    two_triangles(l, red, blue);
    assert_eq!(asks(), 2, "the second set asked once more");
    set_targets(l, &h0);
    two_triangles(l, red, blue);
    assert_eq!(asks(), 2, "a repeat of a set asks for nothing");
    assert_eq!(close(l), S_OK);
    run(&[l]);
    let (first, second) = (read_back(b, rgba), read_back(b, bgra));
    // Red under blue's top half: RGBA memory is r, g, b, a; BGRA's is b, g, r, a.
    assert_eq!(texel(&first, 8, 8), [0, 0, 255, 255], "RGBA, top");
    assert_eq!(texel(&first, 8, 56), [255, 0, 0, 255], "RGBA, bottom");
    assert_eq!(texel(&second, 8, 8), [255, 0, 0, 255], "BGRA, top");
    assert_eq!(texel(&second, 8, 56), [0, 0, 255, 255], "BGRA, bottom");
    for o in [l, a, pso, rgba, bgra] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// --- r1z4: the console's rectangle lists ----------------------------------------------------

// DXIL of a vertex and a pixel shader (SM 6.0), compiled once with the Windows SDK's dxc
// (`-T vs_6_0` and `-T ps_6_0`, entry `main`) from this source (ours, not a title's):
//
//   vs: struct VI { float3 pos : POSITION; float4 col : COLOR; float2 uv : TEXCOORD; };
//       struct VO { float4 pos : SV_Position; float4 col : COLOR; float2 uv : TEXCOORD; };
//       VO main(VI i) { VO o; o.pos = float4(i.pos.xy, 0.5, 1.0); o.col = i.col;
//                       o.uv = i.uv; return o; }
//   ps: struct PI { float4 pos : SV_Position; float4 col : COLOR; float2 uv : TEXCOORD; };
//       float4 main(PI i) : SV_Target0 { return float4(i.col.r, i.col.g, i.uv.x, i.uv.y); }
//
// The title's composite in small: position, colour and texture coordinates from the
// vertex buffer through to the pixel shader, which writes them as the pixel.
/// 3408 bytes.
const VS_RECT: &str = "\
        44584243f9804b388a71ff5a6972e18d83d2c60d01000000500d0000070000003c0000004c000000d4000000600100007402\
        0000800700009c07000053464930080000000000000000000000495347318000000003000000080000000000000068000000\
        0000000000000000030000000000000007030000000000000000000071000000000000000000000003000000010000000f0f\
        0000000000000000000077000000000000000000000003000000020000000303000000000000504f534954494f4e00434f4c\
        4f5200544558434f4f5244004f53473184000000030000000800000000000000680000000000000001000000030000000000\
        00000f000000000000000000000074000000000000000000000003000000010000000f00000000000000000000007a000000\
        00000000000000000300000002000000030c00000000000053565f506f736974696f6e00434f4c4f5200544558434f4f5244\
        0000505356300c010000340000000100000000000000000000000000000000000000ffffffff010000000303000303000000\
        00000000000000000000000028000000000000003000000000504f534954494f4e00434f4c4f5200544558434f4f52440043\
        4f4c4f5200544558434f4f5244006d61696e0000000001000000000000001000000001000000000000000100430003000000\
        0a00000000000000010144000300000010000000000000000102420003000000000000000000000001004403030400001900\
        00000000000001014400030200001f0000000000000001024200030200000100000002000000000000000000000010000000\
        20000000400000008000000000010000000200000000000000000000535441540405000060000100410100004458494c0001\
        000010000000ec0400004243c0de210c0000380100000b82200002000000130000000781239141c80449061032399201840c\
        250508191e048b628010450242920b42841032143808184b0a32428848901420434688a500193242e4480e901122c4504151\
        818ce183e58a0421460651180000060000001b8ce0ffffffff074002a80d84f0ffffffff0320010000004918000002000000\
        1382604220000000892000000f00000032220809206485041322a484041322e384a19014124c888c0b84844c103023002500\
        8a19803902309823408a31445444560c20a21ac2818064200000131472c08774608736688779680372c0870daf500e6dd00e\
        7a500e6d000f7a300772a0077320076d900e71a0077320076d900e78a0077320076d900e7160077a300772d006e9300772a0\
        077320076d900e7640077a600774d006e6100776a0077320076d600e7320077a300772d006e6600774a0077640076de00e78\
        a0077160077a300772a007764007439e0008000000000000000000863c06100001000000000000000c791020000400000000\
        000000c802010e000000321e981419114c908c092647c60443a2121801288632288f22289382280aaa9218012883422802da\
        b1184509040080c00014400244400800791800006b0000001a034c90460213448f0c6feced4d0c24c625c745c60646c625e6\
        06044526864c06c7ec46e6266543104c1088618240101b8481d820100405bbb90902516c180e84982008c00660c3402ccb86\
        80d9300c4a334158a20dc143a22d2ccd8d08d4d3541255d293d304a160260845b321202608853341208c0dc2756d580869a2\
        2a6ab0080a6331f4c4f4243541289e0902716c102e6ec33268135551c33650dd048140885015610d3d3d49114d100a68c3f2\
        81c14455d410061f856d18324f0cb84c597d41bdcda5d1a5bdb96d58083298ac6a1b3682ea362c83365155180cdb40751b96\
        0f0c26aa0a83210c3e0adb309481199cc186610cd000d85028511a00008b34b739bab9090291d0984b3bfb62239b20100a8d\
        b9b4b3af39ba0902b16c30d6800ddac00dde000eaab0b1d9b5b9a49195b9d14d09822a64782e76657273696f6e5302a20919\
        9e8b5d189b5d99dc94a0a84386e7328716465626d7f44656c63625402a91e1b9d0e5c19505b9b9bdd185d1a5bdb9cd4d099a\
        3a64782e76696577496453746174655382a70e199e4b991b9d5c1ed45b9a1bdddc94200dba90e1b98cbdd5b9d195c9cd4d09\
        e000791800004c0000003308801cc4e11c6614013d88433884c38c4280077978077398710ce6000fed100ef4800e330c421e\
        c2c11dcea11c6630053d88433884831bcc033dc8433d8c033dcc788c7470077b08077948877070077a700376788770208719\
        cc110eec900ee1300f6e300fe3f00ef0500e3310c41dde211cd8211dc2611e6630893bbc833bd04339b4033cbc833c84033b\
        ccf0147660077b680737688772680737808770908770600776280776f8057678877780875f08877118877298877998812cee\
        f00eeee00ef5c00eec300362c8a11ce4a11ccca11ce4a11cdc611cca211cc4811dca6106d6904339c84339984339c84339b8\
        c33894433888033b94c32fbc833cfc823bd4033bb0c38cc821077c70037210877370037b080779608770c88777a8077a9881\
        3ce4800f6e400fe5d00ef0000000712000000b00000016300d97ef3cfee20083d83cd4e417b76d02d570f9cee34b93131128\
        353dd4e417b76d000403200d0000000000000000484153481400000000000000c4b0048aafd163ecff6002c065faac6d4458\
        494cac050000600001006b0100004458494c0001000010000000940500004243c0de210c0000620100000b82200002000000\
        130000000781239141c80449061032399201840c250508191e048b628010450242920b42841032143808184b0a3242884890\
        1420434688a500193242e4480e901122c4504151818ce183e58a0421460651180000060000001b8ce0ffffffff074002a80d\
        84f0ffffffff03200100000049180000020000001382604220000000892000000f00000032220809206485041322a4840413\
        22e384a19014124c888c0b84844c1030230025008a19803902309823408a31445444560c20a21ac2818064200000131472c0\
        8774608736688779680372c0870daf500e6dd00e7a500e6d000f7a300772a0077320076d900e71a0077320076d900e78a007\
        7320076d900e7160077a300772d006e9300772a0077320076d900e7640077a600774d006e6100776a0077320076d600e7320\
        077a300772d006e6600774a0077640076de00e78a0077160077a300772a007764007439e0000000000000000000000863c06\
        100001000000000000000c791020000400000000000000c802010e000000321e981419114c908c092647c60443a212180128\
        89622883f22802aa9218012883422802dab1184509040080c0001440024440080000000079180000540000001a034c904602\
        13448f0c6feced4d0c24c625c745c60646c625e606044526864c06c7ec46e6266543104c1088618240101b8481982010c506\
        613028d8cd4d100863c38024c40461793604cb04410048b485a5b911817a9a4aa24a7a729a2014ca04a1583604c404a16026\
        08c4b141a0a80d0bf14091140d1311552c869e989ea4260845334120900d02956d58860b8aa468c086489b20100911aa22ac\
        a1a72729a20942e16c58b80e8aa468f0b8a8da3058dbc765caea0bea6d2e8d2eedcd6dc34284013449d8801191b661192e28\
        92bc011b226dc3c27550247983c745d586410cc6800c360c605006c086a271cc0000aab0b1d9b5b9a49195b9d14d09822a64\
        782e76657273696f6e5302a209199e8b5d189b5d99dc94c0a84386e7328716465626d7f44656c6362548ea90e1b9d8a595dd\
        25914dd185d1954d09963a64782e656e747279506f696e74735302330000791800004c0000003308801cc4e11c6614013d88\
        433884c38c4280077978077398710ce6000fed100ef4800e330c421ec2c11dcea11c6630053d88433884831bcc033dc8433d\
        8c033dcc788c7470077b08077948877070077a700376788770208719cc110eec900ee1300f6e300fe3f00ef0500e3310c41d\
        de211cd8211dc2611e6630893bbc833bd04339b4033cbc833c84033bccf0147660077b680737688772680737808770908770\
        600776280776f8057678877780875f08877118877298877998812ceef00eeee00ef5c00eec300362c8a11ce4a11ccca11ce4\
        a11cdc611cca211cc4811dca6106d6904339c84339984339c84339b8c33894433888033b94c32fbc833cfc823bd4033bb0c3\
        8cc821077c70037210877370037b080779608770c88777a8077a98813ce4800f6e400fe5d00ef0000000712000000b000000\
        16300d97ef3cfee20083d83cd4e417b76d02d570f9cee34b93131128353dd4e417b76d000403200d00000000612000003f00\
        00001304412c10000000060000005425403403500a85403346008220887f6304200882f00700230609008260605443232dc5\
        8841028020181816e14c8731629000200806c6555454738c18240008828181195695202306090082606064c76531c9884102\
        802018181a825d8f32629000200806c6966058b48c182400088281c12959d63023060900826080708ca64dc2884102802018\
        201ca3694e3062900020080608c7681a948c182400088201c2319a26292306090082608070cca64dc6884102802018201cb3\
        694e3162900020080608c76c1a448c182400088201c2319b260d23060900826080704ca54dc8884102802018201c5369ce81\
        0000000000000000\
    ";

/// 3096 bytes.
const PS_RECT: &str = "\
        44584243c80ba57eea6ceb12863adac2f2500c5b01000000180c0000070000003c0000004c000000d800000014010000f001\
        0000e0060000fc06000053464930080000000000000000000000495347318400000003000000080000000000000068000000\
        000000000100000003000000000000000f000000000000000000000074000000000000000000000003000000010000000f03\
        000000000000000000007a00000000000000000000000300000002000000030300000000000053565f506f736974696f6e00\
        434f4c4f5200544558434f4f524400004f534731340000000100000008000000000000002800000000000000400000000300\
        0000000000000f0000000000000053565f54617267657400000050535630d400000034000000000000000000000000000000\
        0000000000000000ffffffff0000000003010003010000000000000000000000000000001000000000000000180000000043\
        4f4c4f5200544558434f4f5244006d61696e0000000001000000000000001000000000000000000000000100440303040000\
        0100000000000000010144000302000007000000000000000102420003020000000000000000000001004410030000000000\
        0000000000000000000000000000010000000200000000000000000000000400000008000000000000000000000053544154\
        e8040000600000003a0100004458494c0001000010000000d00400004243c0de210c0000310100000b822000020000001300\
        00000781239141c80449061032399201840c250508191e048b628010450242920b42841032143808184b0a32428848901420\
        434688a500193242e4480e901122c4504151818ce183e58a0421460651180000060000001b8ce0ffffffff074002a80d84f0\
        ffffffff03200100000049180000020000001382604220000000892000000f00000032220809206485041322a484041322e3\
        84a19014124c888c0b84844c1030230025008a19803902309823408a31445444560c20a21ac2818064200000131472c08774\
        608736688779680372c0870daf500e6dd00e7a500e6d000f7a300772a0077320076d900e71a0077320076d900e78a0077320\
        076d900e7160077a300772d006e9300772a0077320076d900e7640077a600774d006e6100776a0077320076d600e7320077a\
        300772d006e6600774a0077640076de00e78a0077160077a300772a007764007439e0008000000000000000000863c061000\
        01000000000000000c791020000400000000000000c802010d000000321e981419114c908c092647c60443a2121801288632\
        2882f2288942a02a893228841180222810dab1188500000008040020100079180000650000001a034c90460213448f0c6fec\
        ed4d0c24c625c745c60646c625e606044526864c06c7ec46e6266543104c1088618240101b8481d820100405b8b90902516c\
        180e84982008c00660c3402ccb8680d9300c4a334158a20dc143a22d2ccd8dcb94d517d4db5c1a5dda9bdb04a158260805b3\
        21202608453341289c0d0b214d54650d1671012c869e989ea42608c53341208c0dc2b66d58866cba2a6db0868b9b20100711\
        aa22aca1a72729a20d8bf74d57a50d9a77711b06ac03032653565f5461726765741384029a2010c8066123830d0b2106d318\
        54d7601157196c08cc60c3100667006c2894080d0080459adb1cdddc04814868cca59d7db1914d100885c65cdad9d71cdd06\
        430dd6800ddac00ddaa00a1b9b5d9b4b1a59991bdd9420a84286e76257263797f6e63625209a90e1b9d885b1d995c94d098a\
        3a64782e7368616465724d6f64656c5302a412199e0b5d1e5c59909bdb1b5d185dda9bdbdc94a0a94386e762975676974436\
        45174657362578ea90e1b994b9d1c9e541bda5b9d1cd4d09d0a00b199ecbd85b9d1b5d99dcdc94c00d00791800004c000000\
        3308801cc4e11c6614013d88433884c38c4280077978077398710ce6000fed100ef4800e330c421ec2c11dcea11c6630053d\
        88433884831bcc033dc8433d8c033dcc788c7470077b08077948877070077a700376788770208719cc110eec900ee1300f6e\
        300fe3f00ef0500e3310c41dde211cd8211dc2611e6630893bbc833bd04339b4033cbc833c84033bccf0147660077b680737\
        688772680737808770908770600776280776f8057678877780875f08877118877298877998812ceef00eeee00ef5c00eec30\
        0362c8a11ce4a11ccca11ce4a11cdc611cca211cc4811dca6106d6904339c84339984339c84339b8c33894433888033b94c3\
        2fbc833cfc823bd4033bb0c30cc421077c70037a288776808719d1430ef8e006e4200ee7e006f6100ef2c00ee1900fef500f\
        f4000000712000000b00000016300d97ef3cfee20083d83cd4e417b76d02d570f9cee34b93131128353dd4e417b76d000403\
        200d0000000000000000484153481400000000000000d7659870532173d9a03f062cfb6c00e84458494c1405000060000000\
        450100004458494c0001000010000000fc0400004243c0de210c00003c0100000b82200002000000130000000781239141c8\
        0449061032399201840c250508191e048b628010450242920b42841032143808184b0a32428848901420434688a500193242\
        e4480e901122c4504151818ce183e58a0421460651180000060000001b8ce0ffffffff074002a80d84f0ffffffff03200100\
        000049180000020000001382604220000000892000000f00000032220809206485041322a484041322e384a19014124c888c\
        0b84844c1030230025008a19803902309823408a31445444560c20a21ac2818064200000131472c087746087366887796803\
        72c0870daf500e6dd00e7a500e6d000f7a300772a0077320076d900e71a0077320076d900e78a0077320076d900e7160077a\
        300772d006e9300772a0077320076d900e7640077a600774d006e6100776a0077320076d600e7320077a300772d006e66007\
        74a0077640076de00e78a0077160077a300772a007764007439e0000000000000000000000863c0610000100000000000000\
        0c791020000400000000000000c802010d000000321e981419114c908c092647c60443a2121801288962288322280faa9228\
        83421801288202a11d8b51080000804000000201000079180000500000001a034c90460213448f0c6feced4d0c24c625c745\
        c60646c625e606044526864c06c7ec46e6266543104c1088618240101b8481982010c506613028c0cd4d100863c38024c404\
        61813604cb04410048b485a5b97199b2fa827a9b4ba34b7b739b2014ca04a1583604c404a160260845b361211e2892a66122\
        2880c5d013d393d404a1702608c4b141c0b00dcb604194740dd340651304022142558435f4f42445b461d9388892aee1daa8\
        6cc350691d9329ab2faa30b9b332ba0942f14c108864838085c18685f8203090a861222831d8108cc186c123036043d13865\
        000055d8d8ecda5cd2c8cadce8a6044115323c17bb32b9b9b437b72901d1840ccfc52e8ccdae4c6e4a60d421c37399430b23\
        2b936b7a232b639b122475c8f05cecd2caee92c8a6e8c2e8caa6044b1d323c9732373ab93ca8b73437bab929411900000000\
        791800004c0000003308801cc4e11c6614013d88433884c38c4280077978077398710ce6000fed100ef4800e330c421ec2c1\
        1dcea11c6630053d88433884831bcc033dc8433d8c033dcc788c7470077b08077948877070077a700376788770208719cc11\
        0eec900ee1300f6e300fe3f00ef0500e3310c41dde211cd8211dc2611e6630893bbc833bd04339b4033cbc833c84033bccf0\
        147660077b680737688772680737808770908770600776280776f8057678877780875f08877118877298877998812ceef00e\
        eee00ef5c00eec300362c8a11ce4a11ccca11ce4a11cdc611cca211cc4811dca6106d6904339c84339984339c84339b8c338\
        94433888033b94c32fbc833cfc823bd4033bb0c30cc421077c70037a288776808719d1430ef8e006e4200ee7e006f6100ef2\
        c00ee1900fef500ff4000000712000000b00000016300d97ef3cfee20083d83cd4e417b76d02d570f9cee34b93131128353d\
        d4e417b76d000403200d00000000612000001e0000001304412c100000000300000044853003500a54250000000023060900\
        82606050441321c38841028020181855e148023162900020080686655093528c182400088281711d15451823060900826080\
        5c465531c2884102802018209751554530629000200806c86554d5428c182400088201721955e50c080000000000\
    ";

/// The pipeline the title makes for the rectangle shaders: vertices of 24 bytes (POSITION
/// float3 at 0, COLOR RGBA8 at 12, TEXCOORD float2 at 16) in slot 0, no culling, no depth,
/// no blending, `topology_type` declared (19: the console's rectangles; 3: triangles), one
/// RGBA8 target.
fn rect_pso(tag: &str, topology_type: u32) -> This {
    let vs = format!("r1z4 test container: rect vertex {tag}").into_bytes();
    let ps = format!("r1z4 test container: rect pixel {tag}").into_bytes();
    prime_translation(
        "vertex",
        &vs,
        translated_stage(HwStage::Vs, hex(VS_RECT), &[]),
    );
    prime_translation(
        "pixel",
        &ps,
        translated_stage(HwStage::Ps, hex(PS_RECT), &[]),
    );
    // {name, index, format, slot, offset, class, step rate} of 32 bytes each.
    static NAMES: [&[u8]; 3] = [b"POSITION\0", b"COLOR\0", b"TEXCOORD\0"];
    let elements: Vec<u8> = [(0u32, 6u32, 0u32), (0, 28, 12), (0, 16, 16)]
        .iter()
        .zip(NAMES)
        .flat_map(|(&(index, format, offset), name)| {
            let mut e = (name.as_ptr() as u64).to_le_bytes().to_vec();
            e.extend(words(&[index, format, 0, offset, 0, 0]));
            e
        })
        .collect();
    // The layout subobject: the elements' pointer and their count (at +8 and +16).
    let mut layout = (elements.as_ptr() as u64).to_le_bytes().to_vec();
    layout.extend(3u32.to_le_bytes());
    let raster = words(&[3, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0]);
    let mut targets = words(&[28, 0, 0, 0, 0, 0, 0, 0]);
    targets.extend(1u32.to_le_bytes());
    let stream = stream_of(&[
        (1, 8, bytecode(&vs)),
        (2, 8, bytecode(&ps)),
        (8, 4, blend_default()),
        (9, 4, u32::MAX.to_le_bytes().to_vec()),
        (10, 4, raster),
        (21, 4, depth_off()),
        (12, 8, layout),
        (14, 4, topology_type.to_le_bytes().to_vec()),
        (15, 4, targets),
        (16, 4, 0u32.to_le_bytes().to_vec()),
        (17, 4, words(&[1, 0])),
    ]);
    let desc = StreamDesc {
        size: stream.len(),
        stream: stream.as_ptr(),
    };
    let mut p: This = std::ptr::null();
    assert_eq!(
        create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
        S_OK
    );
    // The description's element array and names are read at creation.
    drop(elements);
    p
}

/// `IASetVertexBuffers` of one view.
fn set_vertex_buffer(l: This, slot_index: u32, address: u64, size: u32, stride: u32) {
    let view = VertexView {
        address,
        size,
        stride,
    };
    slot::<extern "system" fn(This, u32, u32, *const VertexView)>(l, 0x180)(
        l, slot_index, 1, &view,
    );
}

/// The three vertices of a rectangle that covers the whole target: top left, bottom left,
/// bottom right; the implied fourth is the top right, `v0 + v2 - v1`. Per vertex:
/// position (x, y, 0), RGBA8 colour, texture coordinates.
/// Colour R is 1 - s and G is t, the texture coordinates are (s, 1 - t), where s and t are
/// the fractions across and down the target: every attribute is linear over it, so the
/// fourth vertex's values are `v0 + v2 - v1` of each.
fn rect_vertices() -> Vec<u32> {
    let vertex = |x: f32, y: f32, rgba: [u8; 4], u: f32, v: f32| {
        [
            x.to_bits(),
            y.to_bits(),
            0f32.to_bits(),
            u32::from_le_bytes(rgba),
            u.to_bits(),
            v.to_bits(),
        ]
    };
    [
        vertex(-1.0, 1.0, [255, 0, 0, 255], 0.0, 1.0),
        vertex(-1.0, -1.0, [255, 255, 0, 255], 0.0, 0.0),
        vertex(1.0, -1.0, [0, 255, 0, 255], 1.0, 0.0),
    ]
    .concat()
}

/// Draws three vertices of [`rect_vertices`] as a rectangle list (IA topology 17) with a
/// pipeline of `topology_type`, and checks that every texel of the target is the
/// interpolant of the rectangle's four corners, the fourth included: the texel is
/// (1 - s, t, s, 1 - t) in RGBA, s and t the fractions of the texel centre.
fn check_rect_draw(name: &str, topology_type: u32) {
    let b = backend();
    let (rt, mut rtv_memory) = (render_target(28), Vec::new());
    let handle = make_rtv(rt, Some([28, 4, 0, 0, 0, 0]), &mut rtv_memory);
    let pso = rect_pso(name, topology_type);
    let at = title() + 0x40000;
    put_words(at, &rect_vertices());
    let a = allocator();
    let l = new_list(a, pso);
    let before = counts();
    let rects = |c: C| COUNTS[c as usize].load(Relaxed);
    let (draws, lost) = (
        rects(C::RectDraws),
        rects(C::RectLostTitleGs) + rects(C::RectLostNoStage) + rects(C::RectLostOther),
    );
    set_targets(l, &handle);
    set_viewport(l, [0.0, 0.0, 64.0, 64.0, 0.0, 1.0]);
    set_scissor(l, [0, 0, 64, 64]);
    set_topology(l, RECTANGLES);
    set_vertex_buffer(l, 0, at as u64, 72, 24);
    set_pipeline(l, pso);
    draw(l, 3);
    assert_eq!(close(l), S_OK);
    run(&[l]);
    let image = read_back(b, rt);
    let mut worst = 0i32;
    for y in 0..64usize {
        for x in 0..64usize {
            let (s, t) = ((x as f32 + 0.5) / 64.0, (y as f32 + 0.5) / 64.0);
            let want = [1.0 - s, t, s, 1.0 - t].map(|c| (c * 255.0).round() as i32);
            let got = texel(&image, x, y).map(i32::from);
            for c in 0..4 {
                worst = worst.max((got[c] - want[c]).abs());
            }
            assert!(
                (0..4).all(|c| (got[c] - want[c]).abs() <= 4),
                "{name}: texel ({x}, {y}) is {got:?}, not {want:?}"
            );
        }
    }
    eprintln!("{name}: all 4096 texels within {worst} of the rectangle's interpolants");
    let after = counts();
    assert_eq!(after.draws - before.draws, 1);
    assert_eq!(after.skipped, before.skipped, "nothing skipped");
    assert_eq!(after.target_failures, before.target_failures);
    assert_eq!(
        rects(C::RectDraws) - draws,
        1,
        "one rectangle-list draw counted"
    );
    assert_eq!(
        rects(C::RectLostTitleGs) + rects(C::RectLostNoStage) + rects(C::RectLostOther),
        lost,
        "none lost"
    );
    for o in [l, a, pso, rt] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}

// r1z4: a rectangle draw's pipeline keys apart from the same pipeline's other draws (the
// key's `rect_list` flag, the geometry stage), and rectangle draws without a pipeline are
// counted by reason.
#[test]
fn vk_cpu_rect_draws_key_apart_and_the_lost_ones_are_counted() {
    use crate::vkpipe::{Bound, WHY_RECT_NO_STAGE, WHY_RECT_TITLE_GS};
    let plain = Bound::new(&[28], 0, 1);
    assert_ne!(plain, plain.clone().with_rects(true));
    assert_eq!(plain, plain.clone().with_rects(false));
    let lost = |c: C| COUNTS[c as usize].load(Relaxed);
    let before = [C::RectLostTitleGs, C::RectLostNoStage, C::RectLostOther].map(lost);
    rect_lost(WHY_RECT_TITLE_GS);
    rect_lost(&format!(
        "{WHY_RECT_NO_STAGE}: a rectangle list without a position"
    ));
    rect_lost("a pipeline that did not come");
    rect_lost("a pipeline that did not come");
    let after = [C::RectLostTitleGs, C::RectLostNoStage, C::RectLostOther].map(lost);
    assert_eq!(
        [0, 1, 2].map(|i| after[i] - before[i]),
        [1, 1, 2],
        "title geometry shader, no stage, other"
    );
}

// r1z4 (run 1158: the composite of the title is a rectangle list of three vertices with
// COLOR and TEXCOORD, white and 0..1, over the whole target; it drew black under vk): a
// pipeline the title declares for rectangles (type 19) drawn with the rectangle list
// covers the whole target, and every attribute, position, colour and texture coordinates,
// continues linearly into the implied fourth corner. VVL clean.
#[test]
fn gpu_vk_a_rectangle_list_covers_its_four_corners_with_every_attribute() {
    if !in_vk("gpu_vk_a_rectangle_list_covers_its_four_corners_with_every_attribute") {
        return;
    }
    check_rect_draw("rect type", 19);
}

// r1z4: a pipeline declared for triangles (type 3) drawn with the console's rectangle list
// at the draw (IA topology 17) is a rectangle draw too: the pipeline for it gets the
// geometry stage. VVL clean.
#[test]
fn gpu_vk_a_rectangle_list_into_a_triangle_pipeline_is_completed_too() {
    if !in_vk("gpu_vk_a_rectangle_list_into_a_triangle_pipeline_is_completed_too") {
        return;
    }
    check_rect_draw("triangle type", 3);
}

// ---- T2.7: the bind path's memo (CPU) -----------------------------------------------------

/// A stage reading `user_data`, root CBVs `cbvs` and root SRVs `srvs`.
fn stage_host(user_data: Vec<UserData>, cbvs: Vec<u8>, srvs: Vec<u8>) -> HostShader {
    let mut h = host_shader(Vec::new(), user_data, srvs, Vec::new());
    h.root_cbvs = cbvs;
    h
}

// Wave 28A: a stage's view plan is `bind_stage`'s walk of its root views (CBVs, SRVs,
// UAVs, in order), each with the bias `bind_stage` finds and `special` on every slot it
// gives itself (memory path, TLAS, host slots); `plain_views` exactly when `host_views`
// passes whatever the switches.
#[test]
fn vk_cpu_w28a_view_plan_is_bind_stages_walk() {
    let walk = |t: &Translated, f: &StageFacts| -> Vec<(RootViewKind, u8, bool, bool)> {
        view_slots(&t.host)
            .into_iter()
            .flat_map(|(k, s)| s.iter().map(move |&s| (k, s)))
            .map(|(k, s)| {
                let special = s == victory_shader::emit::SLOT_MEMORY
                    || s == victory_shader::emit::SLOT_FAULTS
                    || crate::vkrt::is_tlas_slot(s)
                    || s >= HOST_SLOTS;
                (k, s, f.biased(&t.host, s), special)
            })
            .collect()
    };
    let plan = |f: &StageFacts| -> Vec<(RootViewKind, u8, bool, bool)> {
        f.views
            .iter()
            .map(|v| (v.kind, v.slot, v.biased, v.special))
            .collect()
    };
    let mut h = stage_host(
        vec![
            user(0, 2, RootType::Other(USER_VIEW_BIAS), 0),
            user(1, 70, RootType::Other(USER_VIEW_BIAS), 0),
            user(2, 3, RootType::Constants, 0),
        ],
        vec![1],
        vec![2, SLOT_STRIDES, 70],
    );
    h.root_uavs = vec![5];
    let t = Translated {
        host: h,
        used: Vec::new(),
        stores: false,
    };
    let f = StageFacts::of(&t);
    assert_eq!(plan(&f), walk(&t, &f));
    assert_eq!(
        plan(&f),
        vec![
            (RootViewKind::Cbv, 1, false, false),
            (RootViewKind::Srv, 2, true, false),
            (RootViewKind::Srv, SLOT_STRIDES, false, true),
            (RootViewKind::Srv, 70, true, false),
            (RootViewKind::Uav, 5, false, false),
        ]
    );
    assert!(f.plain_views);
    assert!(host_views(&t.host, false).is_ok());
    for slots in [
        vec![victory_shader::emit::SLOT_MEMORY],
        vec![victory_shader::emit::SLOT_RECORDS],
        vec![HOST_SLOTS + 1],
    ] {
        let t = Translated {
            host: stage_host(Vec::new(), Vec::new(), slots.clone()),
            used: Vec::new(),
            stores: false,
        };
        let f = StageFacts::of(&t);
        assert!(!f.plain_views, "{slots:?}");
        assert_eq!(plan(&f), walk(&t, &f));
        assert!(f.views.iter().all(|v| v.special), "{slots:?}");
    }
}

// A stage's mask holds every root slot its user data and root views read; the strides
// table is the backend's (no slot); title memory, the bindless records and a lifted
// ray-tracing structure can change with no root call, so such a stage has no mask.
#[test]
fn vk_cpu_t27_stage_roots_are_the_slots_a_stage_reads() {
    let h = stage_host(
        vec![
            user(0, 0, RootType::Constants, 0),
            user(1, 2, RootType::Table, 0),
            user(2, 4, RootType::Other(USER_VIEW_ADDRESS), 1),
        ],
        vec![1],
        vec![3, SLOT_STRIDES],
    );
    assert_eq!(stage_roots(&h), Some(0b1_1111));
    let mut uav = stage_host(Vec::new(), Vec::new(), Vec::new());
    uav.root_uavs = vec![6];
    assert_eq!(stage_roots(&uav), Some(1 << 6));
    // Slots from 63 up share the top bit.
    let high = stage_host(
        vec![user(0, 70, RootType::Constants, 0)],
        Vec::new(),
        Vec::new(),
    );
    assert_eq!(stage_roots(&high), Some(1 << 63));
    let mut b = BindMemo::default();
    b.set(64);
    assert_eq!(b.dirty, 1 << 63, "a high slot set marks the shared bit");
    // Nothing read: an empty mask (kept whatever roots change).
    assert_eq!(
        stage_roots(&stage_host(Vec::new(), Vec::new(), Vec::new())),
        Some(0)
    );
    for (what, h) in [
        (
            "memory directory",
            stage_host(
                Vec::new(),
                Vec::new(),
                vec![victory_shader::emit::SLOT_MEMORY],
            ),
        ),
        (
            "memory base word",
            stage_host(
                vec![user(0, 0, RootType::Other(USER_MEMORY_BASE), 0)],
                Vec::new(),
                Vec::new(),
            ),
        ),
        (
            "bindless records",
            stage_host(
                Vec::new(),
                Vec::new(),
                vec![victory_shader::emit::SLOT_RECORDS],
            ),
        ),
        (
            "lifted TLAS",
            stage_host(Vec::new(), Vec::new(), vec![crate::vkrt::SLOT_TLAS_BASE]),
        ),
    ] {
        assert_eq!(stage_roots(&h), None, "{what}");
    }
}

// The memo builds only on a complete bind of the same pipeline under the same heaps, with
// the switch on and no more stages than it keeps; then it keeps exactly the stages none of
// whose slots were set since, and a stage with no mask never.
#[test]
fn vk_cpu_t27_memo_keeps_only_untouched_stages_of_the_same_bind() {
    let (p, q, h) = (0x1000usize, 0x2000usize, 7u64);
    let mut m = BindMemo::default();
    assert!(!m.start(true, p, h, 3), "nothing to build on yet");
    let mut stages = [None; MEMO_STAGES];
    stages[0] = Some(0b0011);
    stages[1] = Some(0b0100);
    stages[2] = None;
    m.done(p, h, stages, Some(0b1000));
    assert_eq!(m.dirty, 0);
    // Slot 2 set: stage 1 rebinds, stage 0 keeps, stage 2 (no mask) always rebinds.
    m.set(2);
    let mut probe = m;
    assert!(probe.start(true, p, h, 3));
    let partial = true;
    assert!(probe.keeps(partial, 0));
    assert!(!probe.keeps(partial, 1));
    assert!(!probe.keeps(partial, 2));
    assert!(probe.keeps_uavs(partial), "slot 3 not set");
    assert!(
        !probe.start(true, p, h, 3),
        "a started bind is no base until done"
    );
    // Slot 3 set: the claims are made again.
    let mut uavs = m;
    uavs.set(3);
    assert!(uavs.start(true, p, h, 3));
    assert!(!uavs.keeps_uavs(true));
    // Another pipeline, other heaps, the switch off, too many stages: a whole bind.
    for (on, pipe, heaps, n) in [
        (true, q, h, 3),
        (true, p, h + 1, 3),
        (false, p, h, 3),
        (true, p, h, MEMO_STAGES + 1),
    ] {
        let mut t = m;
        assert!(!t.start(on, pipe, heaps, n), "{on} {pipe:#x} {heaps} {n}");
        assert!(!t.keeps(false, 0) && !t.keeps_uavs(false));
    }
    // A finished bind clears the slots set and takes the new masks.
    let mut d = m;
    let mut next = [None; MEMO_STAGES];
    next[0] = Some(1);
    d.done(q, h, next, None);
    assert_eq!(
        (d.dirty, d.base, d.stages()[0], d.uavs()),
        (0, Some((q, h)), Some(1), None)
    );
    assert!(d.start(true, q, h, 1));
    assert!(!d.keeps_uavs(true), "no UAV mask: claimed at every bind");
}

// Root calls: a value equal to the slot's is no change (generation and memo stay); any
// other bumps the generation and marks the slot, for its bind point only; with the switch
// off every call counts, as before.
#[test]
fn vk_cpu_t27_root_calls_mark_only_real_changes_per_bind_point() {
    let mut roots = [Vec::new(), Vec::new()];
    let mut generation = [0u64; 2];
    let mut memo = [BindMemo::default(); 2];
    let mut spare = Vec::new();
    macro_rules! at {
        ($i:expr) => {
            RootsMut {
                roots: &mut roots[$i],
                generation: &mut generation[$i],
                memo: &mut memo[$i],
                spare: &mut spare,
            }
        };
    }
    put_root(at!(0), 3, Root::Table(0x40), true);
    assert_eq!(
        (generation, memo[0].dirty, memo[1].dirty),
        ([1, 0], 1 << 3, 0)
    );
    memo[0].done(1, 0, [None; MEMO_STAGES], None);
    put_root(at!(0), 3, Root::Table(0x40), true);
    assert_eq!(
        (generation[0], memo[0].dirty),
        (1, 0),
        "the same table again"
    );
    put_root(at!(0), 3, Root::Table(0x80), true);
    assert_eq!((generation[0], memo[0].dirty), (2, 1 << 3));
    put_root(at!(0), 3, Root::View(0x80), true);
    assert_eq!(generation[0], 3, "a view where a table was is a change");
    // Compute: its own generation and memo.
    put_constants(at!(1), 1, &[5, 6], 0, true);
    assert_eq!((generation, memo[1].dirty), ([3, 1], 1 << 1));
    memo[1].done(2, 0, [None; MEMO_STAGES], None);
    put_constants(at!(1), 1, &[5, 6], 0, true);
    put_constants(at!(1), 1, &[6], 1, true);
    assert_eq!((generation[1], memo[1].dirty), (1, 0), "the words it holds");
    put_constants(at!(1), 1, &[7], 1, true);
    assert_eq!((generation[1], memo[1].dirty), (2, 1 << 1));
    assert_eq!(roots[1][1], Root::Constants(vec![5, 7]));
    // Past the words it holds: a change (the slot grows).
    put_constants(at!(1), 1, &[], 4, true);
    assert_eq!(
        (generation[1], &roots[1][1]),
        (3, &Root::Constants(vec![5, 7, 0, 0]))
    );
    assert_eq!(memo[0].dirty, 1 << 3, "graphics untouched by compute");
    // Switch off: equal values still count.
    put_root(at!(0), 3, Root::View(0x80), false);
    put_constants(at!(1), 1, &[5], 0, false);
    assert_eq!(generation, [4, 4]);
}

// Root constants past the user-data words' inline cap keep every word, zeros before the
// first offset set, and a slot that becomes constants again takes a buffer an earlier slot
// gave back (no allocation); a stage reads the same words through either.
#[test]
fn vk_cpu_t27_constants_past_the_inline_cap_reuse_spare_buffers() {
    let mut roots = Vec::new();
    let mut generation = 0u64;
    let mut memo = BindMemo::default();
    let mut spare = Vec::new();
    macro_rules! at {
        () => {
            RootsMut {
                roots: &mut roots,
                generation: &mut generation,
                memo: &mut memo,
                spare: &mut spare,
            }
        };
    }
    let words: Vec<u32> = (100..180).collect();
    put_constants(at!(), 2, &words[..40], 10, true);
    put_constants(at!(), 2, &words[40..], 50, true);
    let Root::Constants(c) = &roots[2] else {
        panic!("constants");
    };
    assert_eq!(c.len(), 90);
    assert!(c[..10].iter().all(|&w| w == 0));
    assert_eq!(&c[10..], &words[..]);
    let ptr = c.as_ptr();
    let data: Vec<UserData> = (0..80)
        .map(|i| user(i, 2, RootType::Constants, i + 10))
        .collect();
    let none = |_: u64| None;
    let read = |roots: &[Root]| {
        user_words(&data, 80, roots, none, none, None)
            .expect("no memory path")
            .words
            .to_vec()
    };
    assert_eq!(read(&roots), words);
    // A table over it gives the buffer back; constants on another slot take it.
    put_root(at!(), 2, Root::Table(0x10), true);
    assert_eq!(spare.len(), 1);
    put_constants(at!(), 5, &words, 10, true);
    let Root::Constants(c) = &roots[5] else {
        panic!("constants");
    };
    assert_eq!(c.as_ptr(), ptr, "the spare buffer, not a new one");
    assert!(c[..10].iter().all(|&w| w == 0), "emptied before reuse");
    assert_eq!(&c[10..], &words[..]);
    assert!(spare.is_empty());
    let data5: Vec<UserData> = (0..80)
        .map(|i| user(i, 5, RootType::Constants, i + 10))
        .collect();
    assert_eq!(
        user_words(&data5, 80, &roots, none, none, None)
            .expect("no memory path")
            .words
            .to_vec(),
        words
    );
    // At most SPARE_CONSTANTS are kept, and no empty buffer.
    let mut many = Vec::new();
    for _ in 0..SPARE_CONSTANTS + 4 {
        keep_spare(&mut many, vec![1]);
    }
    keep_spare(&mut many, Vec::new());
    assert_eq!(many.len(), SPARE_CONSTANTS);
}

/// The draw path's bind as `Side::draw_timed` makes it, over a model recorder that keeps
/// each stage's words until they are set again (`Recorder::set_user_data`): `stages` are
/// the pipeline's stages (their user data), `heap` the bound heap's start. Returns the
/// stages given to the recorder.
#[allow(clippy::too_many_arguments)]
fn model_bind(
    memo: &mut BindMemo,
    last: &mut Option<(usize, u64, u64)>,
    recorder: &mut [Vec<u32>; MEMO_STAGES],
    pipeline: usize,
    generation: u64,
    heap: u64,
    stages: &[Vec<UserData>],
    roots: &[Root],
) -> usize {
    let words = |data: &[UserData]| {
        user_words(data, 8, roots, |_| Some(heap), |_| None, None)
            .expect("no memory path")
            .words
            .to_vec()
    };
    let key = (pipeline, generation, heap);
    if *last == Some(key) {
        return 0;
    }
    *last = None;
    let partial = memo.start(true, pipeline, heap, stages.len());
    let mut masks = if partial {
        memo.stages()
    } else {
        [None; MEMO_STAGES]
    };
    let mut bound = 0;
    for (i, data) in stages.iter().enumerate() {
        if memo.keeps(partial, i) {
            continue;
        }
        recorder[i] = words(data);
        bound += 1;
        masks[i] = stage_roots(&stage_host(data.clone(), Vec::new(), Vec::new()));
    }
    memo.done(pipeline, heap, masks, None);
    *last = Some(key);
    bound
}

// Exactness: over a long random run of root calls (tables, constants past the inline cap,
// views, equal values), pipeline changes and heap changes, the model recorder's words after
// every bind with the memo are those of a full bind, for graphics and compute alike; and
// the memo keeps a good share of the stages.
#[test]
fn vk_cpu_t27_memo_binds_give_the_words_of_a_full_bind() {
    let t = |slot: u8, dword: u32, i: u32| user(i, slot, RootType::Table, dword);
    let k = |slot: u8, dword: u32, i: u32| user(i, slot, RootType::Constants, dword);
    // Two graphics pipelines (vertex / pixel, and a three-stage one) and one compute one.
    let gfx: [Vec<Vec<UserData>>; 2] = [
        vec![vec![k(0, 0, 0), t(1, 0, 1)], vec![t(2, 0, 0), k(3, 70, 1)]],
        vec![
            vec![k(0, 1, 0)],
            vec![t(4, 0, 0)],
            vec![k(3, 0, 0), t(2, 0, 1)],
        ],
    ];
    let cmp: Vec<Vec<UserData>> = vec![vec![k(0, 2, 0), t(5, 0, 1), k(6, 0, 2)]];
    let mut roots = [Vec::new(), Vec::new()];
    let mut generation = [0u64; 2];
    let mut memo = [BindMemo::default(); 2];
    let mut spare = Vec::new();
    let mut last = [None; 2];
    let mut rec = [
        std::array::from_fn::<_, MEMO_STAGES, _>(|_| Vec::new()),
        std::array::from_fn::<_, MEMO_STAGES, _>(|_| Vec::new()),
    ];
    let (mut pipe, mut heap) = (0usize, 0x1_0000u64);
    let (mut bound, mut binds) = (0usize, 0usize);
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    for _ in 0..20_000 {
        let point = next(2) as usize;
        let slot = next(7) as u32;
        let r = RootsMut {
            roots: &mut roots[point],
            generation: &mut generation[point],
            memo: &mut memo[point],
            spare: &mut spare,
        };
        match next(10) {
            0..=2 => put_root(r, slot, Root::Table(0x1_0000 + 0x40 * next(4)), true),
            3 => put_root(r, slot, Root::View(0x9000 + next(3)), true),
            4..=6 => {
                let n = 1 + next(80) as usize;
                let v: Vec<u32> = (0..n).map(|_| next(3) as u32).collect();
                put_constants(r, slot, &v, next(4) as u32, true);
            }
            7 => pipe = next(2) as usize,
            8 if next(8) == 0 => heap = 0x1_0000 - 0x100 * next(2),
            _ => {}
        }
        // A draw and a dispatch.
        let stages = &gfx[pipe];
        let p = 0x100 + pipe;
        bound += model_bind(
            &mut memo[0],
            &mut last[0],
            &mut rec[0],
            p,
            generation[0],
            heap,
            stages,
            &roots[0],
        );
        binds += stages.len();
        bound += model_bind(
            &mut memo[1],
            &mut last[1],
            &mut rec[1],
            0x300,
            generation[1],
            heap,
            &cmp,
            &roots[1],
        );
        binds += cmp.len();
        for (point, stages) in [(0, stages), (1, &cmp)] {
            for (i, data) in stages.iter().enumerate() {
                let full = user_words(data, 8, &roots[point], |_| Some(heap), |_| None, None)
                    .expect("no memory path")
                    .words
                    .to_vec();
                assert_eq!(rec[point][i], full, "bind point {point}, stage {i}");
            }
        }
    }
    assert!(
        bound * 2 < binds,
        "the memo kept most stages: {bound} of {binds} bound"
    );
}

// ---- H23 (`VICTORY_VK_REC_OPT`, CPU) ------------------------------------------------------

fn h23_layout(words: u32, views: &[(u32, RootViewKind)]) -> RootLayout {
    RootLayout {
        user_data_words: words,
        root_views: views.to_vec(),
        ..Default::default()
    }
}

// A stage keep holds only for the same shader and translation, the same layout (word count
// and views), the same heaps, and none of its roots set since; a stage given in full with
// no mask, or a layout past `KEEP_VIEWS`, is never kept.
#[test]
fn vk_cpu_h23_a_stage_keep_needs_the_same_shader_layout_heaps_and_roots() {
    let l = h23_layout(3, &[(0, RootViewKind::Cbv), (1, RootViewKind::Srv)]);
    let mut m = BindMemo::default();
    let ids = (0x1000, 0x2000);
    let mask = root_bit(3) | root_bit(70);
    assert_eq!(
        m.stage_keeps_ids(Stage::Vertex, ids, &l, 1),
        None,
        "nothing kept"
    );
    m.stage_done_ids(Stage::Vertex, Some(ids), &l, 1, Some(mask));
    assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), Some(mask));
    // Another stage keeps its own.
    assert_eq!(m.stage_keeps_ids(Stage::Pixel, ids, &l, 1), None);
    assert_eq!(
        m.stage_keeps_ids(Stage::Vertex, (0x1000, 0x2001), &l, 1),
        None
    );
    assert_eq!(
        m.stage_keeps_ids(Stage::Vertex, (0x1001, 0x2000), &l, 1),
        None
    );
    assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 2), None, "heaps");
    for other in [
        h23_layout(4, &[(0, RootViewKind::Cbv), (1, RootViewKind::Srv)]),
        h23_layout(3, &[(0, RootViewKind::Cbv), (1, RootViewKind::Uav)]),
        h23_layout(3, &[(0, RootViewKind::Cbv), (2, RootViewKind::Srv)]),
        h23_layout(3, &[(0, RootViewKind::Cbv)]),
        h23_layout(
            3,
            &[
                (0, RootViewKind::Cbv),
                (1, RootViewKind::Srv),
                (2, RootViewKind::Srv),
            ],
        ),
    ] {
        assert_eq!(
            m.stage_keeps_ids(Stage::Vertex, ids, &other, 1),
            None,
            "{other:?}"
        );
    }
    // Parts of the layout `bind_stage` does not read do not matter.
    let mut same = l.clone();
    same.push_base = 64;
    same.bounded = 1;
    assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &same, 1), Some(mask));
    // A root it does not read leaves it; one it reads (or any from 63 up) does not.
    m.set(5);
    assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), Some(mask));
    m.set(90);
    assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), None);
    m.stage_done_ids(Stage::Vertex, Some(ids), &l, 1, Some(mask));
    m.set(3);
    assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), None);
    // A complete bind of the T2.7 memo does not clear what a stage was set since.
    m.done(1, 1, [None; MEMO_STAGES], None);
    assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), None);
    // No mask (a miss, or what roots do not say), or no translation: nothing kept.
    m.stage_done_ids(Stage::Vertex, Some(ids), &l, 1, None);
    assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), None);
    m.stage_done_ids(Stage::Vertex, Some(ids), &l, 1, Some(mask));
    m.stage_done_ids(Stage::Vertex, None, &l, 1, Some(mask));
    assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), None);
    // Forgotten.
    m.stage_done_ids(Stage::Vertex, Some(ids), &l, 1, Some(mask));
    m.stage_forget(Stage::Vertex);
    assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &l, 1), None);
    // A layout with more root views than a keep holds.
    let views: Vec<(u32, RootViewKind)> = (0..=KEEP_VIEWS as u32)
        .map(|r| (r, RootViewKind::Srv))
        .collect();
    let wide = h23_layout(3, &views);
    m.stage_done_ids(Stage::Vertex, Some(ids), &wide, 1, Some(mask));
    assert_eq!(m.stage_keeps_ids(Stage::Vertex, ids, &wide, 1), None);
}

/// One stage of a model pipeline for the H23 model: its Vulkan stage, its shader (by id),
/// its user data and its layout.
type H23Stage = (Stage, usize, Vec<UserData>, RootLayout);

/// What the model recorder holds for a Vulkan stage: the shader, the layout and the words
/// it was last given.
type H23Held = Option<(usize, RootLayout, Vec<u32>)>;

/// The draw path's bind as `Side::draw_timed` makes it with H23 (`keep`) or without, over a
/// model recorder that keeps each Vulkan stage's arguments until that stage is given
/// arguments again, whatever the pipeline. Returns (stages given, stages kept by H23).
#[allow(clippy::too_many_arguments)]
fn h23_model_bind(
    memo: &mut BindMemo,
    last: &mut Option<(usize, u64, u64)>,
    recorder: &mut [H23Held; KEEP_STAGES],
    pipeline: usize,
    generation: u64,
    heap: u64,
    stages: &[H23Stage],
    roots: &[Root],
    keep: bool,
) -> (usize, usize) {
    let key = (pipeline, generation, heap);
    if *last == Some(key) {
        return (0, 0);
    }
    *last = None;
    let partial = memo.start(true, pipeline, heap, stages.len());
    let mut masks = if partial {
        memo.stages()
    } else {
        [None; MEMO_STAGES]
    };
    let (mut bound, mut kept) = (0, 0);
    for (i, (stage, id, data, layout)) in stages.iter().enumerate() {
        if memo.keeps(partial, i) {
            continue;
        }
        let ids = (*id, *id + 1);
        if keep && let Some(m) = memo.stage_keeps_ids(*stage, ids, layout, heap) {
            masks[i] = Some(m);
            kept += 1;
            continue;
        }
        let words = user_words(
            data,
            layout.user_data_words as usize,
            roots,
            |_| Some(heap),
            |_| None,
            None,
        )
        .expect("no memory path")
        .words
        .to_vec();
        recorder[*stage as usize] = Some((*id, layout.clone(), words));
        bound += 1;
        let mask = stage_roots(&stage_host(data.clone(), Vec::new(), Vec::new()));
        masks[i] = mask;
        memo.stage_done_ids(*stage, Some(ids), layout, heap, mask);
    }
    memo.done(pipeline, heap, masks, None);
    *last = Some(key);
    (bound, kept)
}

// Exactness of the keep across pipelines: over a long random run of root calls, pipeline
// changes between pipelines that share shaders (some with another layout for the same
// shader) and heap changes, the model recorder holds after every draw, for each stage of
// the draw's pipeline, exactly what a full bind of that stage gives; and the keep gives a
// good share of the stages T2.7 alone gives again.
#[test]
fn vk_cpu_h23_stage_keeps_across_pipelines_give_the_words_of_a_full_bind() {
    let t = |slot: u8, dword: u32, i: u32| user(i, slot, RootType::Table, dword);
    let k = |slot: u8, dword: u32, i: u32| user(i, slot, RootType::Constants, dword);
    let l2 = h23_layout(2, &[(0, RootViewKind::Cbv)]);
    let l3 = h23_layout(3, &[(0, RootViewKind::Cbv)]);
    let l2b = h23_layout(2, &[(1, RootViewKind::Cbv)]);
    // Shaders: vertex 1 and 2, pixel 10 and 11, geometry 20.
    let vs1 = vec![k(0, 0, 0), t(1, 0, 1)];
    let vs2 = vec![k(0, 1, 0)];
    let ps10 = vec![t(2, 0, 0), k(3, 0, 1)];
    let ps11 = vec![t(4, 0, 0), k(3, 1, 1), k(5, 0, 2)];
    let gs20 = vec![k(6, 0, 0)];
    let s = |st: Stage, id: usize, d: &Vec<UserData>, l: &RootLayout| -> H23Stage {
        (st, id, d.clone(), l.clone())
    };
    let pipes: Vec<Vec<H23Stage>> = vec![
        vec![
            s(Stage::Vertex, 1, &vs1, &l2),
            s(Stage::Pixel, 10, &ps10, &l2),
        ],
        vec![
            s(Stage::Vertex, 1, &vs1, &l2),
            s(Stage::Pixel, 11, &ps11, &l3),
        ],
        vec![
            s(Stage::Vertex, 2, &vs2, &l2),
            s(Stage::Pixel, 10, &ps10, &l2),
        ],
        vec![
            s(Stage::Vertex, 1, &vs1, &l2),
            s(Stage::Geometry, 20, &gs20, &l2),
            s(Stage::Pixel, 11, &ps11, &l3),
        ],
        // The same vertex shader with another layout: never kept from the others.
        vec![
            s(Stage::Vertex, 1, &vs1, &l2b),
            s(Stage::Pixel, 10, &ps10, &l3),
        ],
    ];
    for keep in [false, true] {
        let mut roots = Vec::new();
        let mut generation = 0u64;
        let mut memo = BindMemo::default();
        let mut spare = Vec::new();
        let mut last = None;
        let mut rec: [H23Held; KEEP_STAGES] = Default::default();
        let (mut pipe, mut heap) = (0usize, 0x1_0000u64);
        let (mut bound, mut kept) = (0usize, 0usize);
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for _ in 0..30_000 {
            let slot = next(7) as u32;
            let r = RootsMut {
                roots: &mut roots,
                generation: &mut generation,
                memo: &mut memo,
                spare: &mut spare,
            };
            match next(12) {
                0..=1 => put_root(r, slot, Root::Table(0x1_0000 + 0x40 * next(4)), true),
                2 => put_root(r, slot, Root::View(0x9000 + next(3)), true),
                3..=4 => {
                    let n = 1 + next(4) as usize;
                    let v: Vec<u32> = (0..n).map(|_| next(3) as u32).collect();
                    put_constants(r, slot, &v, next(2) as u32, true);
                }
                5..=9 => pipe = next(pipes.len() as u64) as usize,
                10 if next(16) == 0 => heap = 0x1_0000 - 0x100 * next(2),
                _ => {}
            }
            let stages = &pipes[pipe];
            let (b, kx) = h23_model_bind(
                &mut memo,
                &mut last,
                &mut rec,
                0x100 + pipe,
                generation,
                heap,
                stages,
                &roots,
                keep,
            );
            bound += b;
            kept += kx;
            for (stage, id, data, layout) in stages {
                let full = user_words(
                    data,
                    layout.user_data_words as usize,
                    &roots,
                    |_| Some(heap),
                    |_| None,
                    None,
                )
                .expect("no memory path")
                .words
                .to_vec();
                assert_eq!(
                    rec[*stage as usize],
                    Some((*id, layout.clone(), full)),
                    "keep {keep}, pipeline {pipe}, stage {stage:?}"
                );
            }
        }
        if keep {
            assert!(
                kept * 5 > bound,
                "the keep across pipelines kept a good share: {kept} kept, {bound} bound"
            );
        } else {
            assert_eq!(kept, 0);
        }
    }
}

// ---- Wave 12B (`VICTORY_VK_RECORD_OPT`, CPU) ---------------------------------------------

fn used(
    kind: victory_shader::ResourceType,
    root: RootType,
    slot: u8,
    offset: u32,
) -> victory_shader::UsedResource {
    victory_shader::UsedResource {
        kind,
        root,
        table_offset_dwords: offset,
        lower_bound: 0,
        stride: 0,
        dwords: 8,
        user_data: 0,
        slot,
    }
}

// A shader's facts are what the bind path asked of its translation at every bind: the
// memory path, the stage's root mask, which root views are biased (below and from slot
// 64), and its table UAVs in `used` order with their slots' mask.
#[test]
fn vk_cpu_w12b_stage_facts_match_the_walks() {
    use victory_shader::ResourceType as R;
    let hosts = [
        stage_host(
            vec![
                user(0, 0, RootType::Constants, 0),
                user(1, 2, RootType::Table, 0),
                user(2, 3, RootType::Other(USER_VIEW_BIAS), 0),
                user(3, 70, RootType::Other(USER_VIEW_BIAS), 0),
            ],
            vec![1],
            vec![3, SLOT_STRIDES],
        ),
        stage_host(
            vec![user(0, 0, RootType::Other(USER_MEMORY_BASE), 0)],
            Vec::new(),
            Vec::new(),
        ),
        stage_host(
            Vec::new(),
            Vec::new(),
            vec![victory_shader::emit::SLOT_MEMORY],
        ),
        stage_host(Vec::new(), Vec::new(), Vec::new()),
    ];
    let used_list = vec![
        used(R::Srv, RootType::Table, 2, 0),
        used(R::Uav, RootType::Table, 5, 3),
        used(R::Uav, RootType::Other(9), 6, 0),
        used(R::Uav, RootType::Table, 1, 7),
        used(R::Cbv, RootType::Table, 4, 0),
    ];
    for (i, host) in hosts.into_iter().enumerate() {
        let t = Translated {
            host,
            used: used_list.clone(),
            stores: true,
        };
        let f = StageFacts::of(&t);
        assert_eq!(f.uses_memory, uses_memory(&t.host), "host {i}");
        assert_eq!(f.roots, stage_roots(&t.host), "host {i}");
        for slot in 0..=255u8 {
            let scan = t
                .host
                .user_data
                .iter()
                .any(|u| u.slot == slot && u.root == RootType::Other(USER_VIEW_BIAS));
            assert_eq!(f.biased(&t.host, slot), scan, "host {i} slot {slot}");
        }
        assert_eq!(&f.table_uavs[..], &[(5, 3), (1, 7)], "host {i}");
        assert_eq!(f.uav_roots, (1 << 5) | (1 << 1), "host {i}");
    }
    let empty = StageFacts::of(&translated(Vec::new(), Vec::new(), Vec::new(), Vec::new()));
    assert!(empty.table_uavs.is_empty());
    assert_eq!(empty.uav_roots, 0);
    assert_eq!(empty.roots, Some(0));
    assert!(!empty.uses_memory);
}

// A list's pipeline cache answers only for the key it was given, a key that maps to the
// same entry replaces it, and a cleared cache (a new recording) answers nothing.
#[test]
fn vk_cpu_w12b_pipe_cache_answers_its_keys_only() {
    use ash::vk::Handle;
    let pipe = |n: u64| Pipeline {
        pipeline: vk::Pipeline::from_raw(n),
        layout: vk::PipelineLayout::null(),
        bind_point: vk::PipelineBindPoint::GRAPHICS,
        optimised: true,
        push: [victory_vk::shader::pipeline::StagePush::default(); 6],
        push_bytes: 0,
        robust: false,
        strip_cut: false,
        uav_writes: false,
    };
    let mut c: PipeCache<GfxKey> = PipeCache::new();
    let k1: GfxKey = (0x1000, [28, 0, 0, 0, 0, 0, 0, 0], 1, 45, 1, false);
    let mut k2 = k1;
    k2.5 = true;
    let mut k3 = k1;
    k3.1[0] = 10;
    assert_eq!(c.get(gfx_slot(&k1), &k1), None);
    c.put(gfx_slot(&k1), k1, pipe(1));
    assert_eq!(
        c.get(gfx_slot(&k1), &k1).map(|p| p.pipeline),
        Some(pipe(1).pipeline)
    );
    for other in [k2, k3] {
        assert_eq!(c.get(gfx_slot(&other), &other), None, "{other:?}");
    }
    // The same entry under another key: the newer key holds it.
    c.put(gfx_slot(&k1), k2, pipe(2));
    assert_eq!(c.get(gfx_slot(&k1), &k1), None);
    assert_eq!(
        c.get(gfx_slot(&k1), &k2).map(|p| p.pipeline),
        Some(pipe(2).pipeline)
    );
    c.clear();
    assert_eq!(c.get(gfx_slot(&k1), &k2), None);
    let mut m: PipeCache<usize> = PipeCache::new();
    for a in (0..64usize).map(|i| 0x7000_0000 + i * 0x340) {
        m.put(pipe_slot(a), a, pipe(a as u64));
        assert_eq!(
            m.get(pipe_slot(a), &a).map(|p| p.pipeline),
            Some(pipe(a as u64).pipeline)
        );
    }
    let hits = (0..64usize)
        .map(|i| 0x7000_0000 + i * 0x340)
        .filter(|a| m.get(pipe_slot(*a), a).is_some())
        .count();
    assert!(hits <= PIPE_CACHE, "a direct-mapped cache of {PIPE_CACHE}");
}

// ---- Wave 17A ------------------------------------------------------------------------

#[test]
fn w17a_settle_keeps_a_twin_only_for_a_dispatch_writing_it_unread() {
    let same = |a: &u32, b: &u32| a == b;
    // Pending: shadow maps 1 and 2. The next dispatch writes 1 and reads
    // texture 7 through an SRV: 1 stays pending, 2 goes back.
    assert_eq!(
        twins_settle_plan(&[1, 2], &[1], Some(&[7][..]), same),
        vec![false, true]
    );
    // It also reads 1 through an SRV: 1 goes back first.
    assert_eq!(
        twins_settle_plan(&[1, 2], &[1, 2], Some(&[1][..]), same),
        vec![true, false]
    );
    // A dispatch that may read anything (no translation, heap-indexed
    // views): everything goes back.
    assert_eq!(
        twins_settle_plan(&[1, 2], &[1, 2], None, same),
        vec![true, true]
    );
    assert!(twins_settle_plan(&[], &[1], None, same).is_empty());
}

/// W40-4 `VICTORY_VK_TWIN_LAZY_BACK`: a dispatch that does not name a
/// pending twin's texture leaves it pending; one whose table SRVs name
/// it, or that reads the view heap by index, sends it back first; with
/// the switch off the Wave 17A rule (back before every dispatch not
/// writing it) is kept, reason by reason.
#[test]
fn w40_lazy_twin_back_waits_for_a_reader() {
    let same = |a: &u32, b: &u32| a == b;
    use Settle::{Heap, Srv, Stay, Unwritten};
    // Pending: 1 and 2. A dispatch writing nothing twinned, reading 7.
    assert_eq!(
        twins_settle_why(&[1, 2], &[], Some(&[7][..]), true, same),
        vec![Stay, Stay],
        "an unrelated dispatch leaves both pending"
    );
    assert_eq!(
        twins_settle_why(&[1, 2], &[], Some(&[7][..]), false, same),
        vec![Unwritten, Unwritten],
        "=0: both go back"
    );
    // Writing 1, reading 2 through an SRV: 2 goes back, 1 stays.
    assert_eq!(
        twins_settle_why(&[1, 2], &[1], Some(&[2][..]), true, same),
        vec![Stay, Srv]
    );
    // Reading 1 through an SRV while writing it: back first, either way.
    for lazy in [true, false] {
        assert_eq!(
            twins_settle_why(&[1], &[1], Some(&[1][..]), lazy, same),
            vec![Srv]
        );
    }
    // Heap-indexed (or untranslated): everything goes back.
    for lazy in [true, false] {
        assert_eq!(
            twins_settle_why(&[1, 2], &[1], None, lazy, same),
            vec![Heap, Heap]
        );
    }
    // `=0` is the Wave 17A plan exactly.
    for (pending, writes, reads) in [
        (&[1u32, 2][..], &[1u32][..], Some(&[7u32][..])),
        (&[1, 2], &[1, 2], Some(&[1][..])),
        (&[1, 2], &[], None),
        (&[3], &[3], Some(&[][..])),
    ] {
        let old = twins_settle_plan(pending, writes, reads, same);
        let why = twins_settle_why(pending, writes, reads, false, same);
        assert_eq!(old, why.iter().map(|&s| s != Stay).collect::<Vec<_>>());
    }
}

/// One recording of twin uses, as the list side runs them with the
/// switch on: per dispatch the copies into and back out of the twin of
/// texture 1 (one subresource), with `Draw` flushing everything.
#[derive(Clone, Copy)]
enum Call {
    /// A dispatch writing texture 1's twin; `true`: also reading 1 by SRV.
    Shadow(bool),
    /// A dispatch writing nothing twinned.
    Other,
    /// A depth draw into texture 1 (marks it stale, flushes).
    DepthDraw,
    Close,
}

/// (copies into the twin, copies back) for `calls` with the deferral, and
/// as before Wave 17A (a copy back after every shadow dispatch, a copy in
/// whenever stale).
fn w17a_simulate(calls: &[Call]) -> ((u32, u32), (u32, u32)) {
    let same = |a: &u32, b: &u32| a == b;
    let (mut stale, mut pending) = (true, false);
    let (mut into, mut back) = (0, 0);
    let (mut stale_old, mut into_old, mut back_old) = (true, 0, 0);
    for &c in calls {
        match c {
            Call::Shadow(reads) => {
                let reads_v: Vec<u32> = if reads { vec![1] } else { vec![9] };
                if pending
                    && twins_settle_plan(&[1u32], &[1], Some(reads_v.as_slice()), same)
                        == vec![true]
                {
                    back += 1;
                    pending = false;
                }
                if !pending && stale {
                    into += 1;
                    stale = false;
                }
                pending = true;
                if stale_old {
                    into_old += 1;
                    stale_old = false;
                }
                back_old += 1;
            }
            Call::Other => {
                if pending && twins_settle_plan(&[1u32], &[], Some(&[][..]), same) == vec![true] {
                    back += 1;
                    pending = false;
                }
            }
            Call::DepthDraw | Call::Close => {
                if pending {
                    back += 1;
                    pending = false;
                }
                if matches!(c, Call::DepthDraw) {
                    stale = true;
                    stale_old = true;
                }
            }
        }
    }
    ((into, back), (into_old, back_old))
}

#[test]
fn w17a_consecutive_shadow_dispatches_keep_the_twin_hot() {
    use Call::*;
    // Four tiled shadow dispatches in a row: one copy in, one back
    // (before: one in, four back).
    let (now, old) = w17a_simulate(&[
        Shadow(false),
        Shadow(false),
        Shadow(false),
        Shadow(false),
        Close,
    ]);
    assert_eq!(now, (1, 1));
    assert_eq!(old, (1, 4));
    // A depth draw between them: back before it, in again after it.
    let (now, old) = w17a_simulate(&[Shadow(false), DepthDraw, Shadow(false), Close]);
    assert_eq!(now, (2, 2));
    assert_eq!(old, (2, 2));
    // A dispatch that reads the depth texture through an SRV: the twin's
    // writes go back before it.
    let (now, _) = w17a_simulate(&[Shadow(false), Shadow(true), Close]);
    assert_eq!(now, (1, 2));
    // An unrelated dispatch in between: the twin's writes go back (it may
    // read the depth texture through a view not listed).
    let (now, _) = w17a_simulate(&[Shadow(false), Other, Shadow(false), Close]);
    assert_eq!(now, (1, 2));
}

#[test]
fn w17a_discard_covers_only_whole_textures() {
    // The all-subresources form.
    assert!(discard_covers([u32::MAX, 0, 0, 0], (1, 6)));
    // Subresource index 0 of a one-subresource texture.
    assert!(discard_covers([0, 0, 0, 0], (1, 1)));
    assert!(!discard_covers([0, 0, 0, 0], (1, 6)));
    // An explicit range over every mip and slice, or past them.
    assert!(discard_covers([0, 1, 0, 6], (1, 6)));
    assert!(discard_covers([0, u32::MAX, 0, u32::MAX], (1, 3)));
    // One face of a cube, or from slice 1.
    assert!(!discard_covers([0, 1, 2, 1], (1, 6)));
    assert!(!discard_covers([0, 1, 1, 5], (1, 6)));
}

#[test]
fn vk_cpu_wait_pipelines_env_honors_standard_and_larp_switches() {
    let none = |_: &str| None;
    assert!(
        !wait_pipelines_from(none),
        "default uses async pipelines (bounded wait) for normal play"
    );
    for key in [
        "WAIT_PIPELINES",
        "LARP_WAIT_PIPELINES",
        "VICTORY_WAIT_PIPELINES",
    ] {
        let off = |k: &str| (k == key).then(|| "0".to_string());
        assert!(!wait_pipelines_from(off), "{key}=0 must allow skipping");
        let on = |k: &str| (k == key).then(|| "1".to_string());
        assert!(wait_pipelines_from(on), "{key}=1 must enable full waits");
    }
    assert!(
        wait_pipelines_from(|k| (k == "VICTORY_ASYNC_PIPELINES").then(|| "0".to_string())),
        "VICTORY_ASYNC_PIPELINES=0 must enable full waits"
    );
    assert!(
        !wait_pipelines_from(|k| (k == "VICTORY_ASYNC_PIPELINES").then(|| "1".to_string())),
        "VICTORY_ASYNC_PIPELINES=1 must allow skipping"
    );
    // Explicit wait switch overrides VICTORY_ASYNC_PIPELINES=1.
    let both = |k: &str| match k {
        "VICTORY_WAIT_PIPELINES" => Some("1".to_string()),
        "VICTORY_ASYNC_PIPELINES" => Some("1".to_string()),
        _ => None,
    };
    assert!(wait_pipelines_from(both));
}
