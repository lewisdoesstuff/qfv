//! Buffer, texture and resolve copies recorded.

use super::*;

impl Side {
    /// `CopyBufferRegion` (L08).
    pub(crate) fn copy_buffer_region(
        &mut self,
        dst: This,
        dst_offset: u64,
        src: This,
        src_offset: u64,
        len: u64,
    ) {
        self.invalidate_draw_fastpath_why(super::super::InvReason::Work);
        self.clear_indirect_caches();
        if let Some(mut o) = self.open() {
            let r = (|| {
                let to = title_range(dst, dst_offset, len)?;
                let from = title_range(src, src_offset, len)?;
                o.copy_bytes(to, from, len)
            })();
            done(r, "CopyBufferRegion");
        }
    }

    /// `CopyMemoryToMemoryX` (L14): both addresses are title memory.
    pub(crate) fn copy_memory(&mut self, dst: u64, src: u64, len: u64) {
        self.invalidate_draw_fastpath_why(super::super::InvReason::Work);
        self.clear_indirect_caches();
        if dst == 0 || src == 0 {
            return;
        }
        if let Some(mut o) = self.open() {
            done(o.copy_bytes(dst, src, len), "CopyMemoryToMemoryX");
        }
    }

    /// `CopyResource` (L09): two buffers (as many bytes as both have) or two
    /// textures (every subresource both have).
    pub(crate) fn copy_resource(&mut self, dst: This, src: This) {
        self.invalidate_draw_fastpath_why(super::super::InvReason::Work);
        self.clear_indirect_caches();
        if let Some(mut o) = self.open() {
            done(o.copy_resource(dst, src), "CopyResource");
        }
    }

    /// `CopyTextureRegion` (L10, R11).
    pub(crate) fn copy_texture_region(
        &mut self,
        dst: Location,
        xyz: [u32; 3],
        src: Location,
        source_box: Option<[u32; 6]>,
    ) {
        self.invalidate_draw_fastpath_why(super::super::InvReason::Work);
        self.clear_indirect_caches();
        if let Some(mut o) = self.open() {
            done(
                o.copy_texture_region(dst, xyz, src, source_box),
                "CopyTextureRegion",
            );
        }
    }

    /// `ResolveSubresource` (L11). `format` (the resolve's) is the images'
    /// own: there are no stand-ins.
    pub(crate) fn resolve_subresource(
        &mut self,
        dst: This,
        dst_sub: u32,
        src: This,
        src_sub: u32,
        _format: u32,
    ) {
        self.invalidate_draw_fastpath_why(super::super::InvReason::Work);
        self.clear_indirect_caches();
        if let Some(mut o) = self.open() {
            done(
                o.resolve_subresource(dst, dst_sub, src, src_sub),
                "ResolveSubresource",
            );
        }
    }
}

impl Open<'_> {
    /// `len` bytes from title address `src` to `dst`.
    fn copy_bytes(&mut self, dst: u64, src: u64, len: u64) -> Result<(), Why> {
        if len == 0 {
            return Err(Why::Empty);
        }
        let to = self.card(dst, len)?;
        let from = self.card(src, len)?;
        let overlap = to.buffer == from.buffer
            && to.offset < from.offset + len
            && from.offset < to.offset + len;
        if overlap && to.offset == from.offset {
            // One range onto itself: the bytes are already there.
            say_overlap(format_args!(
                "buffer range onto itself: title {src:#x} len {len:#x}"
            ));
            count(K::OverlapSame, 1);
            return Ok(());
        }
        self.rec.note_named_as(Range::new(src, len), "copy-src");
        self.rec.note_gpu_write_as(Range::new(dst, len), "copy-dst");
        if overlap {
            // Mirror fix (12-19): `vkCmdCopyBuffer` takes no overlapping
            // regions, the title's copy is a memmove: through the trip
            // buffer, its write before its read.
            say_overlap(format_args!(
                "buffer ranges overlap, moved through the trip buffer: title {src:#x} -> {dst:#x} len {len:#x}, card offsets {:#x} -> {:#x}",
                from.offset, to.offset
            ));
            let trip = self.rec.trip_buffer(len).ok_or(Why::Overlap)?;
            use vk::AccessFlags2 as A;
            use vk::PipelineStageFlags2 as S;
            self.rec
                .copy_buffer((trip, 0), (from.buffer, from.offset), len);
            self.rec.own_barrier(
                S::ALL_TRANSFER,
                A::TRANSFER_WRITE,
                S::ALL_TRANSFER,
                A::TRANSFER_READ,
            );
            self.rec.copy_buffer((to.buffer, to.offset), (trip, 0), len);
            count(K::OverlapMoves, 1);
            count(K::BufferCopies, 1);
            return Ok(());
        }
        self.rec
            .copy_buffer((to.buffer, to.offset), (from.buffer, from.offset), len);
        count(K::BufferCopies, 1);
        Ok(())
    }

    fn copy_resource(&mut self, dst: This, src: This) -> Result<(), Why> {
        if dst == src {
            if let Some((at, size)) = crate::resource::buffer_bytes(dst) {
                say_overlap(format_args!(
                    "CopyResource of buffer {dst:?} onto itself: title {:#x} size {size:#x}",
                    at as usize
                ));
            } else if let Some(t) = crate::vk_tex::global().lookup(&TexKey::Resource(dst as usize))
            {
                let tex = t.texture();
                say_overlap(format_args!(
                    "CopyResource of texture t{} {dst:?} onto itself: {:?} dxgi {} {:?} mips {}",
                    tex.id.0, tex.format, tex.desc.dxgi, tex.desc.extent, tex.desc.mips
                ));
            } else {
                say_overlap(format_args!("CopyResource of {dst:?} onto itself"));
            }
            return Err(Why::Overlap);
        }
        let buffers = (
            crate::resource::buffer_bytes(dst),
            crate::resource::buffer_bytes(src),
        );
        if let (Some((to, a)), Some((from, b))) = buffers {
            return self.copy_bytes(to as usize as u64, from as usize as u64, a.min(b));
        }
        let (dt, st) = (self.texture(dst)?, self.texture(src)?);
        super::super::flip::note_copy(u64::from(dt.id.0));
        crate::vk_tex::global().note_card_copy(dt.id);
        super::super::alias_use(self.alias, self.rec, &dt, crate::vk_alias_own::kind::COPY);
        self.written(dst);
        let (d, s): (&Texture, &Texture) = (&dt, &st);
        let aspect = aspects_of(s.format);
        // AMD blocker 2: a D24S8 made as D32S8 copies as the D24S8 it is
        // (`fmt::copy_format`): with each other, not with real D32S8s.
        if !copy_compatible(
            s.desc.dxgi,
            copy_format(s.desc.dxgi, s.format),
            copy_format(d.desc.dxgi, d.format),
        ) || aspects_of(d.format) != aspect
            || d.desc.samples != s.desc.samples
        {
            return Err(format_refused(
                "CopyResource",
                format_args!(
                    "src dxgi {} {:?} x{:?}, dst dxgi {} {:?} x{:?}",
                    s.desc.dxgi, s.format, s.desc.samples, d.desc.dxgi, d.format, d.desc.samples
                ),
            ));
        }
        if d.image == s.image {
            say_overlap(format_args!(
                "CopyResource between textures t{} and t{} of one image",
                s.id.0, d.id.0
            ));
            return Err(Why::Overlap);
        }
        let mips = s.desc.mips.min(d.desc.mips).max(1);
        let layers = layers_of(s).min(layers_of(d));
        let regions = whole_regions(
            s.desc.extent,
            d.desc.extent,
            mips,
            layers,
            aspect,
            (s.first_level, d.first_level),
        );
        if regions.is_empty() {
            return Err(Why::NotHeld);
        }
        self.rec.copy_image(d.image, s.image, &regions);
        count(K::TextureCopies, 1);
        Ok(())
    }

    fn copy_texture_region(
        &mut self,
        dst: Location,
        xyz: [u32; 3],
        src: Location,
        source_box: Option<[u32; 6]>,
    ) -> Result<(), Why> {
        match (dst.kind, src.kind) {
            (SUBRESOURCE, SUBRESOURCE) => self.image_to_image(dst, xyz, src, source_box),
            (SUBRESOURCE, FOOTPRINT) => self.upload(dst, xyz, src, source_box),
            (FOOTPRINT, SUBRESOURCE) => self.read_back(dst, xyz, src, source_box),
            _ => Err(Why::Kind),
        }
    }

    fn image_to_image(
        &mut self,
        dst: Location,
        xyz: [u32; 3],
        src: Location,
        source_box: Option<[u32; 6]>,
    ) -> Result<(), Why> {
        let (dt, st) = (self.texture(dst.resource)?, self.texture(src.resource)?);
        super::super::flip::note_copy(u64::from(dt.id.0));
        crate::vk_tex::global().note_card_copy(dt.id);
        super::super::alias_use(self.alias, self.rec, &dt, crate::vk_alias_own::kind::COPY);
        self.written(dst.resource);
        let (d, s): (&Texture, &Texture) = (&dt, &st);
        // AMD blocker 2: a D24S8 made as D32S8 is judged as a D24S8
        // (`fmt::copy_format`); the copies still name the images' formats.
        let (sf, df) = (
            copy_format(s.desc.dxgi, s.format),
            copy_format(d.desc.dxgi, d.format),
        );
        let same = copy_compatible(s.desc.dxgi, sf, df);
        let blocks = if same {
            None
        } else {
            block_copy(s.desc.dxgi, d.desc.dxgi)
        };
        // r1z2: a depth or stencil plane between two formats that store it
        // alike goes through a buffer (below).
        let trip = if same || blocks.is_some() {
            None
        } else {
            let (ds, ss) = (
                sub_of(d, dst.footprint.offset as u32)?,
                sub_of(s, src.footprint.offset as u32)?,
            );
            let aspect = aspect_of(s, ss)?;
            (aspect_of(d, ds)? == aspect)
                .then(|| depth_trip_bytes(sf, df, aspect))
                .flatten()
        };
        if (!same && blocks.is_none() && trip.is_none()) || d.desc.samples != s.desc.samples {
            return Err(format_refused(
                "CopyTextureRegion image to image",
                format_args!(
                    "src dxgi {} {:?} x{:?}, dst dxgi {} {:?} x{:?}",
                    s.desc.dxgi, s.format, s.desc.samples, d.desc.dxgi, d.format, d.desc.samples
                ),
            ));
        }
        let (ds, ss) = (
            sub_of(d, dst.footprint.offset as u32)?,
            sub_of(s, src.footprint.offset as u32)?,
        );
        let aspect = aspect_of(s, ss)?;
        if aspect_of(d, ds)? != aspect {
            return Err(format_refused(
                "CopyTextureRegion image to image",
                format_args!(
                    "aspects {:?} into {:?} ({:?} into {:?})",
                    aspect,
                    aspect_of(d, ds)?,
                    s.format,
                    d.format
                ),
            ));
        }
        let (corner, extent) = match blocks {
            None => copy_extent(
                source_box,
                mip_extent(s.desc.extent, ss.mip),
                xyz,
                mip_extent(d.desc.extent, ds.mip),
            )
            .ok_or(Why::Empty)?,
            Some((sb, db)) => block_copy_extent(
                source_box,
                mip_extent(s.desc.extent, ss.mip),
                sb,
                xyz,
                mip_extent(d.desc.extent, ds.mip),
                db,
            )?,
        };
        if d.image == s.image
            && ds.mip == ss.mip
            && base_layer(d, ds) == base_layer(s, ss)
            && boxes_overlap((corner, extent), (xyz, extent))
        {
            return Err(Why::Overlap);
        }
        let offset = |c: [u32; 3]| -> Result<vk::Offset3D, Why> {
            let v = |n: u32| i32::try_from(n).map_err(|_| Why::Bounds);
            Ok(vk::Offset3D {
                x: v(c[0])?,
                y: v(c[1])?,
                z: v(c[2])?,
            })
        };
        if let Some(texel) = trip {
            let len = u64::from(extent.width)
                * u64::from(extent.height)
                * u64::from(extent.depth)
                * u64::from(texel);
            // Wave 19A bit 2: a depth plane by one depth-writing draw, no
            // buffer between (D32S8 <-> D32; the card can't `vkCmdCopyImage`
            // between the two formats).
            let d32 = |f| f == vk::Format::D32_SFLOAT || f == vk::Format::D32_SFLOAT_S8_UINT;
            if crate::vkrt::w19a_bits() & crate::vkrt::W19A_R1Z2_DIRECT != 0
                && aspect == vk::ImageAspectFlags::DEPTH
                && texel == 4
                && d32(s.format)
                && d32(d.format)
                && extent.depth == 1
                && s.desc.samples == vk::SampleCountFlags::TYPE_1
                && s.desc.usage.contains(vk::ImageUsageFlags::SAMPLED)
                && d.desc
                    .usage
                    .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
            {
                let at = |c: [u32; 3]| -> Result<vk::Offset2D, Why> {
                    let o = offset(c)?;
                    Ok(vk::Offset2D { x: o.x, y: o.y })
                };
                let (from, to) = (at(corner)?, at(xyz)?);
                if self.rec.depth_to_depth(
                    (s.image, s.format, ss.level, base_layer(s, ss)),
                    from,
                    (d.image, d.format, ds.level, base_layer(d, ds)),
                    to,
                    vk::Extent2D {
                        width: extent.width,
                        height: extent.height,
                    },
                ) {
                    count(K::TextureCopies, 1);
                    W19A_R1Z2[0].fetch_add(1, Relaxed);
                    W19A_R1Z2[1].fetch_add(len, Relaxed);
                    return Ok(());
                }
            }
            // Device-local scratch of the recording (`VICTORY_VK_TRIP_VRAM`),
            // else host staging (system memory: the bus both ways).
            let vram = trip_vram_on().then(|| self.rec.trip_buffer(len)).flatten();
            let piece = match vram {
                Some(buffer) => {
                    count(K::TripsVram, 1);
                    TripThrough { buffer, offset: 0 }
                }
                None => {
                    let p = match self.b.staging.take(
                        victory_vk::mem::staging::Direction::Down,
                        len,
                        16,
                    ) {
                        Ok(p) => p,
                        Err(e) => {
                            tracing::warn!(error = %e, len, "vk: no staging for a depth copy between formats");
                            return Err(Why::Bounds);
                        }
                    };
                    self.rec.hold(p.ticket);
                    count(K::TripsStaged, 1);
                    TripThrough {
                        buffer: p.buffer,
                        offset: p.offset,
                    }
                }
            };
            let layers = |aspect, mip, layer| vk::ImageSubresourceLayers {
                aspect_mask: aspect,
                mip_level: mip,
                base_array_layer: layer,
                layer_count: 1,
            };
            let out = vk::BufferImageCopy2::default()
                .buffer_offset(piece.offset)
                .image_subresource(layers(aspect, ss.level, base_layer(s, ss)))
                .image_offset(offset(corner)?)
                .image_extent(extent);
            let back = vk::BufferImageCopy2::default()
                .buffer_offset(piece.offset)
                .image_subresource(layers(aspect, ds.level, base_layer(d, ds)))
                .image_offset(offset(xyz)?)
                .image_extent(extent);
            self.rec.copy_image_to_buffer(piece.buffer, s.image, &[out]);
            if vram.is_some() {
                // The copy out before the copy back, nothing else: the
                // title's own barriers order the images (as a direct copy).
                use vk::AccessFlags2 as A;
                use vk::PipelineStageFlags2 as S;
                self.rec.own_barrier(
                    S::ALL_TRANSFER,
                    A::TRANSFER_WRITE,
                    S::ALL_TRANSFER,
                    A::TRANSFER_READ,
                );
            } else {
                self.rec.barrier(&[COARSE]);
            }
            self.rec
                .copy_buffer_to_image(d.image, piece.buffer, &[back]);
            count(K::TextureCopies, 1);
            {
                use crate::vk_tex::twin::{C_TRIP, C_TRIP_BYTES, COPY10};
                COPY10[C_TRIP].fetch_add(1, Relaxed);
                COPY10[C_TRIP_BYTES].fetch_add(len, Relaxed);
            }
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::info!(
                    src = ?s.format,
                    dst = ?d.format,
                    ?aspect,
                    "vk: a depth plane copied between formats through staging (r1z2; said once)"
                );
            }
            return Ok(());
        }
        let region = vk::ImageCopy2::default()
            .src_subresource(vk::ImageSubresourceLayers {
                aspect_mask: aspect,
                mip_level: ss.level,
                base_array_layer: base_layer(s, ss),
                layer_count: 1,
            })
            .src_offset(offset(corner)?)
            .dst_subresource(vk::ImageSubresourceLayers {
                aspect_mask: aspect,
                mip_level: ds.level,
                base_array_layer: base_layer(d, ds),
                layer_count: 1,
            })
            .dst_offset(offset(xyz)?)
            .extent(extent);
        self.rec.copy_image(d.image, s.image, &[region]);
        count(K::TextureCopies, 1);
        Ok(())
    }

    /// What a footprint copy needs of its image: its layout, the subresource
    /// and its aspect. A multi-plane depth image is not copied through a
    /// footprint (the planes' footprints are of other texel sizes).
    fn footprint_side(
        &mut self,
        texture: This,
        sub_index: u64,
        fp: &Fp,
    ) -> Result<(Arc<TexImage>, Sub, vk::ImageAspectFlags, Layout), Why> {
        let vt = self.texture(texture)?;
        let t: &Texture = &vt;
        let sub = sub_of(t, sub_index as u32)?;
        let aspects = aspects_of(t.format);
        if aspects.as_raw().count_ones() != 1 {
            return Err(format_refused(
                "CopyTextureRegion footprint",
                format_args!(
                    "a multi-aspect image: dxgi {} {:?} plane {} footprint dxgi {}",
                    t.desc.dxgi, t.format, sub.plane, fp.format
                ),
            ));
        }
        let aspect = plane_aspect(aspects, sub.plane).ok_or(Why::Bounds)?;
        let Some(layout) = layout_of(fp.format) else {
            return Err(format_refused(
                "CopyTextureRegion footprint",
                format_args!(
                    "no layout for footprint dxgi {} (image dxgi {} {:?})",
                    fp.format, t.desc.dxgi, t.format
                ),
            ));
        };
        if Some(layout) != layout_of_dxgi(t.desc.dxgi) {
            return Err(format_refused(
                "CopyTextureRegion footprint",
                format_args!(
                    "footprint dxgi {} against image dxgi {} {:?}",
                    fp.format, t.desc.dxgi, t.format
                ),
            ));
        }
        Ok((vt, sub, aspect, layout))
    }

    /// A footprint of a title buffer into a texture.
    fn upload(
        &mut self,
        dst: Location,
        xyz: [u32; 3],
        src: Location,
        source_box: Option<[u32; 6]>,
    ) -> Result<(), Why> {
        let fp = fp_of(src.footprint);
        let (vt, sub, aspect, layout) =
            self.footprint_side(dst.resource, dst.footprint.offset, &fp)?;
        super::super::flip::note_copy(u64::from(vt.id.0));
        crate::vk_tex::global().note_card_copy(vt.id);
        super::super::alias_use(self.alias, self.rec, &vt, crate::vk_alias_own::kind::UPLOAD);
        self.written(dst.resource);
        let t: &Texture = &vt;
        let subject = Subject {
            extent: mip_extent(t.desc.extent, sub.mip),
            aspect,
            mip: sub.level,
            layer: base_layer(t, sub),
        };
        let plan = plan_footprint(Dir::ToImage, &fp, layout, &subject, xyz, source_box)?;
        let (start, len) = self.footprint_bytes(src.resource, &fp, &plan)?;
        let at = self.card(start, len)?;
        let offset = at.offset + plan.shift;
        if !offset_ok(offset, layout.block_bytes) {
            return Err(Why::Alignment);
        }
        let region = plan.region.buffer_offset(offset);
        self.rec.note_named_as(Range::new(start, len), "tex-upload");
        self.rec.copy_buffer_to_image(t.image, at.buffer, &[region]);
        count(K::Uploads, 1);
        {
            use crate::vk_tex::twin::{C_UPLOAD, C_UPLOAD_BYTES, COPY10};
            COPY10[C_UPLOAD].fetch_add(1, Relaxed);
            COPY10[C_UPLOAD_BYTES].fetch_add(len, Relaxed);
        }
        Ok(())
    }

    /// A texture subresource into a footprint of a title buffer (R11): the
    /// card writes the title's memory.
    fn read_back(
        &mut self,
        dst: Location,
        xyz: [u32; 3],
        src: Location,
        source_box: Option<[u32; 6]>,
    ) -> Result<(), Why> {
        if xyz != [0; 3] {
            // A destination corner other than the footprint's origin.
            return Err(Why::Kind);
        }
        let fp = fp_of(dst.footprint);
        let (vt, sub, aspect, layout) =
            self.footprint_side(src.resource, src.footprint.offset, &fp)?;
        let t: &Texture = &vt;
        let subject = Subject {
            extent: mip_extent(t.desc.extent, sub.mip),
            aspect,
            mip: sub.level,
            layer: base_layer(t, sub),
        };
        let plan = plan_footprint(Dir::ToBuffer, &fp, layout, &subject, [0; 3], source_box)?;
        let (start, len) = self.footprint_bytes(dst.resource, &fp, &plan)?;
        let at = self.card(start, len)?;
        let offset = at.offset + plan.shift;
        if !offset_ok(offset, layout.block_bytes) {
            return Err(Why::Alignment);
        }
        let region = plan.region.buffer_offset(offset);
        self.rec
            .note_gpu_write_as(Range::new(start, len), "copy-region");
        self.rec.copy_image_to_buffer(at.buffer, t.image, &[region]);
        count(K::Readbacks, 1);
        {
            use crate::vk_tex::twin::{C_READBACK, C_READBACK_BYTES, COPY10};
            COPY10[C_READBACK].fetch_add(1, Relaxed);
            COPY10[C_READBACK_BYTES].fetch_add(len, Relaxed);
        }
        Ok(())
    }

    /// The title address and length of the bytes a footprint copy touches in
    /// `buffer`, checked to be inside it.
    fn footprint_bytes(&self, buffer: This, fp: &Fp, plan: &Planned) -> Result<(u64, u64), Why> {
        let len = plan.shift.checked_add(plan.span).ok_or(Why::Bounds)?;
        let start = title_range(buffer, fp.offset, len)?;
        Ok((start, len))
    }

    fn resolve_subresource(
        &mut self,
        dst: This,
        dst_sub: u32,
        src: This,
        src_sub: u32,
    ) -> Result<(), Why> {
        let (dt, st) = (self.texture(dst)?, self.texture(src)?);
        super::super::flip::note_copy(u64::from(dt.id.0));
        crate::vk_tex::global().note_card_copy(dt.id);
        super::super::alias_use(
            self.alias,
            self.rec,
            &dt,
            crate::vk_alias_own::kind::RESOLVE,
        );
        self.written(dst);
        let (d, s): (&Texture, &Texture) = (&dt, &st);
        let (ds, ss) = (sub_of(d, dst_sub)?, sub_of(s, src_sub)?);
        if d.format != s.format || aspects_of(d.format) != vk::ImageAspectFlags::COLOR {
            return Err(format_refused(
                "ResolveSubresource",
                format_args!("{:?} into {:?}", s.format, d.format),
            ));
        }
        let one = vk::SampleCountFlags::TYPE_1;
        if s.desc.samples == one || d.desc.samples != one {
            return Err(Why::Samples);
        }
        // The console clips a larger source to the destination: the extent
        // both have.
        let (a, b) = (
            mip_extent(s.desc.extent, ss.mip),
            mip_extent(d.desc.extent, ds.mip),
        );
        let layers = |t: &Texture, sub: Sub| vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: sub.level,
            base_array_layer: base_layer(t, sub),
            layer_count: 1,
        };
        let region = vk::ImageResolve2::default()
            .src_subresource(layers(s, ss))
            .dst_subresource(layers(d, ds))
            .extent(vk::Extent3D {
                width: a.width.min(b.width),
                height: a.height.min(b.height),
                depth: 1,
            });
        self.rec.resolve(d.image, s.image, &[region]);
        count(K::Resolves, 1);
        Ok(())
    }
}
