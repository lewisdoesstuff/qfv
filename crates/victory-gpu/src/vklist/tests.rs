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

mod bind_memo;
mod console;
mod fixed_state;
mod gpu_compute;
mod gpu_draws;
mod graphics;
mod harness;
mod phases;
mod shaders;
mod stage_args;
mod twins;

use graphics::*;
use harness::*;
use shaders::*;
