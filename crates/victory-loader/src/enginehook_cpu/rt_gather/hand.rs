//! What the commit does through the title: its functions, called on the
//! walk's thread as the title's walk calls them, and its memory.

use super::core::commit::{Hands, RECORD, REQUEST};
use super::core::entry::Unported;
use super::core::mem::{Memory, Process};
use super::core::pieces::Geometry;
use super::{
    GEOMETRY, GIVEN, GeometryFn, GivenFn, INSTANCE, InstanceFn, NEAR, NearFn, Places, TAGGED, TAIL,
    TaggedFn, TailFn, kept, title,
};

/// Room the title's functions read and fill with aligned moves.
#[repr(C, align(32))]
struct Aligned<T>(T);

/// The title's functions and memory, on the thread that runs the walk.
pub(super) struct Hand {
    m: Process,
    places: &'static Places,
}

impl Hand {
    /// # Safety
    /// The calling thread stands in the title's walk: it may read and write
    /// what that walk does, and `places` are its image's.
    pub(super) unsafe fn new(places: &'static Places) -> Self {
        // SAFETY: by contract.
        Self {
            m: unsafe { Process::new() },
            places,
        }
    }
}

impl Memory for Hand {
    #[inline(always)]
    fn bytes<const N: usize>(&self, at: u64) -> [u8; N] {
        self.m.bytes(at)
    }
    #[inline(always)]
    fn ask(&self, at: u64) {
        self.m.ask(at);
    }
}

impl Hands for Hand {
    fn write(&mut self, at: u64, bytes: &[u8]) {
        // SAFETY: the commit writes where the title's walk writes: its
        // globals and the records its functions answered with, on the
        // walk's thread, in the walk's place.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()) };
    }
    fn build_record(
        &mut self,
        request: &mut [u8; REQUEST],
        out: &mut [u8; RECORD],
        third: u32,
        fourth: u32,
        fifth: u32,
        sixth: u8,
    ) {
        let (mut asked, mut made) = (Aligned(*request), Aligned([0u8; 0x80]));
        // SAFETY: the title's function, called as the walk's head calls it:
        // it reads the request and fills the record.
        unsafe {
            let f: extern "system" fn(*mut u8, *mut u8, u32, u32, u32, u8) -> usize =
                title(self.places.build_record);
            f(
                asked.0.as_mut_ptr(),
                made.0.as_mut_ptr(),
                third,
                fourth,
                fifth,
                sixth,
            );
        }
        *request = asked.0;
        out.copy_from_slice(&made.0[..RECORD]);
    }
    fn given(&mut self, arm: Unported, scene: u64, record: u64, rest: [u64; 6]) -> u32 {
        // SAFETY: the title's function of this arm, set by `install`; the
        // slots stand in the arms' own order.
        let f: GivenFn = unsafe { kept(&GIVEN[arm as usize]) };
        let [a3, a4, a5, a6, a7, a8] = rest.map(|x| x as usize);
        f(scene as usize, record as usize, a3, a4, a5, a6, a7, a8) as u32
    }
    fn scene_instance(&mut self, scene: u64, record: [u64; 3], geometry: u64) -> u32 {
        let (record, rows) = (Aligned(record), Aligned([[0u8; 16]; 4]));
        self.instance(
            scene,
            &raw const record.0 as u64,
            geometry,
            &rows.0,
            0,
            0,
            0x40,
            0,
            0,
            [0; 4],
        )
    }
    fn tail(&mut self, scene: u64) {
        // SAFETY: the walk's last function, set by `install`.
        let f: TailFn = unsafe { kept(&TAIL) };
        f(scene as usize);
    }
    fn geometry(
        &mut self,
        scene: u64,
        entity: u64,
        piece: u64,
        a: &Geometry,
        local: &mut u16,
    ) -> u64 {
        // SAFETY: "find or make the geometry", set by `install`, with the
        // closure's arguments.
        let f: GeometryFn = unsafe { kept(&GEOMETRY) };
        f(
            scene as usize,
            entity as usize,
            piece as usize,
            a.level as usize,
            &raw mut *local as usize,
            a.v528 as usize,
            a.v530 as usize,
            a.flags as usize,
            a.a9 as usize,
            a.which as usize,
            a.v318 as usize,
            a.v5a8 as usize,
            0,
            0,
            0,
            a.attached as usize,
            a.counted as usize,
            a.a18.into(),
            a.bit56.into(),
            a.a20.into(),
            a.a21 as usize,
        ) as u64
    }
    fn instance(
        &mut self,
        scene: u64,
        record: u64,
        geometry: u64,
        rows: &[[u8; 16]; 4],
        a5: u32,
        a6: u8,
        mask: u8,
        a8: u32,
        a9: u64,
        last: [u8; 4],
    ) -> u32 {
        let rows = Aligned(*rows);
        // SAFETY: "add an instance", set by `install`.
        let f: InstanceFn = unsafe { kept(&INSTANCE) };
        let [a10, a11, a12, a13] = last.map(usize::from);
        f(
            scene as usize,
            record as usize,
            geometry as usize,
            &raw const rows.0 as usize,
            a5 as usize,
            a6.into(),
            mask.into(),
            a8 as usize,
            a9 as usize,
            a10,
            a11,
            a12,
            a13,
        ) as u32
    }
    fn near(
        &mut self,
        scene: u64,
        record: u64,
        a3: u32,
        a4: u32,
        a5: u16,
        a6: u32,
        out: Option<&mut u32>,
        a8: u8,
    ) -> bool {
        let out = out.map_or(0, |out| &raw mut *out as usize);
        // SAFETY: the "near" function, set by `install`.
        let f: NearFn = unsafe { kept(&NEAR) };
        f(
            scene as usize,
            record as usize,
            a3 as usize,
            a4 as usize,
            a5.into(),
            a6 as usize,
            out,
            a8.into(),
        ) as u8
            != 0
    }
    fn entity_record(&mut self, entity: u64) -> u64 {
        // SAFETY: the title's function from the walk's row, as the walk calls it.
        unsafe { title::<extern "system" fn(u64) -> u64>(self.places.entity_record)(entity) }
    }
    fn tag_row(&mut self, entity: u64) {
        // SAFETY: as above.
        unsafe { title::<extern "system" fn(u64) -> usize>(self.places.tag_row)(entity) };
    }
    fn touch(&mut self, table: u64, second_form: bool) {
        let at = if second_form {
            self.places.touch_second
        } else {
            self.places.touch
        };
        // SAFETY: as above; the second argument is the walk's 0.
        unsafe { title::<extern "system" fn(u64, u32) -> usize>(at)(table, 0) };
    }
    fn height_place(&mut self, table: u64, key: i32) -> (u64, u32, bool) {
        #[repr(C)]
        struct Place {
            groups: u64,
            unused: u32,
            index: u32,
            made: u8,
        }
        let mut place = Aligned(Place {
            groups: 0,
            unused: 0,
            index: 0,
            made: 0,
        });
        // SAFETY: as above: the table, room for the answer, the key.
        unsafe {
            title::<extern "system" fn(u64, *mut Place, *const i32) -> usize>(
                self.places.height_place,
            )(table, &raw mut place.0, &raw const key)
        };
        (place.0.groups, place.0.index, place.0.made == 1)
    }
    fn kind_record(&mut self, record: u64, pointer: u64, count: u32) {
        // SAFETY: as above; the fourth argument is the closure's 0.
        unsafe {
            title::<extern "system" fn(u64, u64, u32, u32) -> usize>(self.places.kind_record)(
                record, pointer, count, 0,
            )
        };
    }
    fn handle_flag(&self, handle: u32) -> u32 {
        // SAFETY: a pure function of the title, as the look asks it.
        unsafe { title::<extern "system" fn(u32) -> u32>(self.places.handle_flag)(handle) }
    }
    fn tagged(&mut self, entity: u64, pointer: u64, count: u32) -> bool {
        // SAFETY: the title's row, set by `install`.
        let f: TaggedFn = unsafe { kept(&TAGGED) };
        f(entity as usize, pointer as usize, count as usize) as u8 != 0
    }
    fn pool_room(&self) -> u32 {
        // SAFETY: a number of the thread's kind, read through the title's own function.
        unsafe { title::<extern "system" fn() -> u32>(self.places.pool_room)() }
    }
    fn body_geometry(&mut self, entity: u64, body: u64, own: bool) -> u64 {
        let at = if own {
            self.places.body_geometry_own_fn
        } else {
            self.places.body_geometry_fn
        };
        // SAFETY: the title's function from the walk's row, as the walk calls it.
        unsafe { title::<extern "system" fn(u64, u64) -> u64>(at)(entity, body) }
    }
    fn curve(&self, kind: u8, size: f32, distance: f32) -> f32 {
        // SAFETY: as above: a byte and two floats, a float back.
        unsafe {
            title::<extern "system" fn(u8, f32, f32) -> f32>(self.places.curve)(
                kind, size, distance,
            )
        }
    }
    fn mark(&mut self, body: u64, word: u32, number: u32) {
        let pair = [word, number];
        // SAFETY: as above: the body and a pair of dwords.
        unsafe {
            title::<extern "system" fn(u64, *const [u32; 2]) -> usize>(self.places.mark)(
                body,
                &raw const pair,
            )
        };
    }
    fn grow_marked_rows(&mut self, capacity: u32) {
        // SAFETY: as above.
        unsafe {
            title::<extern "system" fn(u32) -> usize>(self.places.grow_marked_rows)(capacity)
        };
    }
}
