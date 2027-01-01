//! Zero-dependency Win32 virtual memory (`MEM_RESERVE` / `MEM_COMMIT` / `MEM_DECOMMIT`),
//! zero-copy `MapViewOfFile` read-only file mapping (ready for Phase 3 NNUE weights),
//! and `BELOW_NORMAL_PRIORITY_CLASS` process priority control.

#[cfg(windows)]
mod imp {
    use core::ffi::c_void;
    use core::ptr;
    use core::sync::atomic::{AtomicBool, Ordering};
    use engine::{buckets_for_mb, TTBucket, TTStorage};
    use std::path::Path;

    const MEM_COMMIT: u32 = 0x0000_1000;
    const MEM_RESERVE: u32 = 0x0000_2000;
    const MEM_DECOMMIT: u32 = 0x0000_4000;
    const MEM_RELEASE: u32 = 0x0000_8000;
    #[allow(dead_code)]
    const PAGE_READONLY: u32 = 0x02;
    const PAGE_READWRITE: u32 = 0x04;
    #[allow(dead_code)]
    const GENERIC_READ: u32 = 0x8000_0000;
    #[allow(dead_code)]
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    #[allow(dead_code)]
    const OPEN_EXISTING: u32 = 3;
    #[allow(dead_code)]
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
    #[allow(dead_code)]
    const FILE_MAP_READ: u32 = 0x0004;
    const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
    #[allow(dead_code)]
    const INVALID_HANDLE_VALUE: isize = -1;

    #[link(name = "kernel32")]
    extern "system" {
        fn VirtualAlloc(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_allocation_type: u32,
            fl_protect: u32,
        ) -> *mut c_void;
        fn VirtualFree(
            lp_address: *mut c_void,
            dw_size: usize,
            dw_free_type: u32,
        ) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn SetPriorityClass(h_process: *mut c_void, dw_priority_class: u32) -> i32;
        #[allow(dead_code)]
        fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *mut c_void,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: *mut c_void,
        ) -> *mut c_void;
        #[allow(dead_code)]
        fn GetFileSizeEx(h_file: *mut c_void, lp_file_size: *mut i64) -> i32;
        #[allow(dead_code)]
        fn CreateFileMappingW(
            h_file: *mut c_void,
            lp_file_mapping_attributes: *mut c_void,
            fl_protect: u32,
            dw_maximum_size_high: u32,
            dw_maximum_size_low: u32,
            lp_name: *const u16,
        ) -> *mut c_void;
        #[allow(dead_code)]
        fn MapViewOfFile(
            h_file_mapping_object: *mut c_void,
            dw_desired_access: u32,
            dw_file_offset_high: u32,
            dw_file_offset_low: u32,
            dw_number_of_bytes_to_map: usize,
        ) -> *mut c_void;
        #[allow(dead_code)]
        fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
        #[allow(dead_code)]
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    pub fn set_below_normal_priority() -> bool {
        unsafe { SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS) != 0 }
    }

    /// Win32 lazy-commit TT storage:
    /// - reserves virtual space with `MEM_RESERVE` (zero Private Bytes at idle)
    /// - commits pages on first search via `MEM_COMMIT` (OS guarantees zero-fill)
    /// - returns physical pages to Windows on idle timeout via `MEM_DECOMMIT`
    pub struct VirtualAllocTTStorage {
        ptr: *mut TTBucket,
        bytes: usize,
        buckets: usize,
        committed: AtomicBool,
    }

    unsafe impl Send for VirtualAllocTTStorage {}
    unsafe impl Sync for VirtualAllocTTStorage {}

    impl VirtualAllocTTStorage {
        pub fn new_mb(mb: usize) -> Result<Self, String> {
            let buckets = buckets_for_mb(mb);
            let bytes = buckets * core::mem::size_of::<TTBucket>();
            let raw = unsafe { VirtualAlloc(ptr::null_mut(), bytes, MEM_RESERVE, PAGE_READWRITE) };
            if raw.is_null() {
                return Err(format!("VirtualAlloc MEM_RESERVE failed for {bytes} bytes"));
            }
            Ok(Self {
                ptr: raw as *mut TTBucket,
                bytes,
                buckets,
                committed: AtomicBool::new(false),
            })
        }
    }

    impl Drop for VirtualAllocTTStorage {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    let _ = VirtualFree(self.ptr as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
    }

    impl TTStorage for VirtualAllocTTStorage {
        fn bucket_count(&self) -> usize {
            self.buckets
        }

        fn ensure_committed(&self) -> bool {
            if self.committed.load(Ordering::Acquire) {
                return true;
            }
            let res = unsafe {
                VirtualAlloc(self.ptr as *mut c_void, self.bytes, MEM_COMMIT, PAGE_READWRITE)
            };
            if res.is_null() {
                return false;
            }
            self.committed.store(true, Ordering::Release);
            true
        }

        fn decommit(&self) {
            if !self.committed.load(Ordering::Acquire) {
                return;
            }
            let ok = unsafe { VirtualFree(self.ptr as *mut c_void, self.bytes, MEM_DECOMMIT) };
            if ok != 0 {
                self.committed.store(false, Ordering::Release);
            }
        }

        fn is_committed(&self) -> bool {
            self.committed.load(Ordering::Acquire)
        }

        fn as_ptr(&self) -> *const TTBucket {
            self.ptr
        }

        fn clear(&self) {
            if self.committed.load(Ordering::Acquire) {
                if self.bytes <= 64 * 1024 * 1024 {
                    // Fast in-place zeroing for <=64 MiB avoids kernel page-fault storms on ucinewgame.
                    unsafe {
                        core::ptr::write_bytes(self.ptr as *mut u8, 0, self.bytes);
                    }
                } else {
                    self.decommit();
                    let _ = self.ensure_committed();
                }
            }
        }
    }

    /// Zero-copy read-only memory-mapped file (ready for Phase 3 `.nnue` weights).
    #[allow(dead_code)]
    pub struct MappedFile {
        view: *const u8,
        len: usize,
        mapping: *mut c_void,
        file: *mut c_void,
    }

    unsafe impl Send for MappedFile {}
    unsafe impl Sync for MappedFile {}

    #[allow(dead_code)]
    impl MappedFile {
        pub fn open(path: &Path) -> Result<Self, String> {
            use std::os::windows::ffi::OsStrExt;
            let wide: Vec<u16> = path
                .as_os_str()
                .encode_wide()
                .chain(core::iter::once(0))
                .collect();
            let file = unsafe {
                CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ,
                    FILE_SHARE_READ,
                    ptr::null_mut(),
                    OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL,
                    ptr::null_mut(),
                )
            };
            if file.is_null() || (file as isize) == INVALID_HANDLE_VALUE {
                return Err(format!("CreateFileW failed for {}", path.display()));
            }
            let mut size: i64 = 0;
            if unsafe { GetFileSizeEx(file, &mut size) } == 0 || size <= 0 {
                unsafe {
                    CloseHandle(file);
                }
                return Err(format!("invalid file size for {}", path.display()));
            }
            let mapping =
                unsafe { CreateFileMappingW(file, ptr::null_mut(), PAGE_READONLY, 0, 0, ptr::null()) };
            if mapping.is_null() {
                unsafe {
                    CloseHandle(file);
                }
                return Err(format!("CreateFileMappingW failed for {}", path.display()));
            }
            let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) };
            if view.is_null() {
                unsafe {
                    CloseHandle(mapping);
                    CloseHandle(file);
                }
                return Err(format!("MapViewOfFile failed for {}", path.display()));
            }
            Ok(Self {
                view: view as *const u8,
                len: size as usize,
                mapping,
                file,
            })
        }

        pub fn as_bytes(&self) -> &[u8] {
            unsafe { core::slice::from_raw_parts(self.view, self.len) }
        }
    }

    impl AsRef<[u8]> for MappedFile {
        fn as_ref(&self) -> &[u8] {
            self.as_bytes()
        }
    }

    impl engine::nnue::WeightBytes for MappedFile {}

    impl Drop for MappedFile {
        fn drop(&mut self) {
            unsafe {
                if !self.view.is_null() {
                    let _ = UnmapViewOfFile(self.view as *const c_void);
                }
                if !self.mapping.is_null() {
                    let _ = CloseHandle(self.mapping);
                }
                if !self.file.is_null() {
                    let _ = CloseHandle(self.file);
                }
            }
        }
    }
}

#[cfg(windows)]
#[allow(unused_imports)]
pub use imp::{set_below_normal_priority, MappedFile, VirtualAllocTTStorage};

#[cfg(not(windows))]
pub fn set_below_normal_priority() -> bool {
    false
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use engine::TTStorage;
    use std::io::Write;
    use std::sync::atomic::Ordering;

    #[test]
    fn virtual_alloc_reserve_commit_decommit_zeroed() {
        let storage = VirtualAllocTTStorage::new_mb(16).expect("reserve 16 MB");
        assert!(!storage.is_committed());
        assert!(storage.ensure_committed());
        assert!(storage.is_committed());

        // Write non-zero pattern into first bucket.
        unsafe {
            let p = storage.as_ptr() as *mut u64;
            p.write(0xCAFE_BABE_1234_5678);
            assert_eq!(p.read(), 0xCAFE_BABE_1234_5678);
        }

        // Decommit and recommit -> Windows must return zero-filled pages.
        storage.decommit();
        assert!(!storage.is_committed());
        assert!(storage.ensure_committed());
        assert!(storage.is_committed());
        unsafe {
            let p = storage.as_ptr() as *const u64;
            assert_eq!(p.read(), 0, "recommitted pages must be zeroed by Windows");
        }
        let _ = Ordering::Relaxed;
    }

    #[test]
    fn map_view_of_file_reads_zero_copy_bytes() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("engine_mmap_test_{}.tmp", std::process::id()));
        let payload = b"CLEAN_ROOM_NNUE_MAP_TEST_2027";
        {
            let mut f = std::fs::File::create(&path).expect("create temp");
            f.write_all(payload).expect("write temp");
        }
        let mapped = MappedFile::open(&path).expect("MapViewOfFile open");
        assert_eq!(mapped.as_bytes(), payload);
        drop(mapped);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn map_view_of_file_loads_fastnet_nnue_zero_copy() {
        engine::init();
        let dir = std::env::temp_dir();
        let path = dir.join(format!("engine_fastnet_mmap_{}.bin", std::process::id()));
        let bytes = engine::nnue::make_synthetic_weights::<128, 1>(0x55AA);
        std::fs::write(&path, &bytes).expect("write synthetic fastnet");

        let mapped = MappedFile::open(&path).expect("open mmap fastnet");
        let net_mmap = engine::FastNet::from_storage(Box::new(mapped)).expect("parse mmap net");
        let net_vec = engine::FastNet::from_bytes(bytes).expect("parse vec net");

        let pos = engine::Position::startpos();
        let mut a0 = engine::nnue::AlignedAcc::<128>::default();
        let mut a1 = engine::nnue::AlignedAcc::<128>::default();
        net_mmap.refresh_full(&pos, 0, &mut a0);
        net_mmap.refresh_full(&pos, 1, &mut a1);
        let ev_mmap = net_mmap.forward_simd(&a0.data, &a1.data, engine::nnue::output_bucket(&pos));

        let mut b0 = engine::nnue::AlignedAcc::<128>::default();
        let mut b1 = engine::nnue::AlignedAcc::<128>::default();
        net_vec.refresh_full(&pos, 0, &mut b0);
        net_vec.refresh_full(&pos, 1, &mut b1);
        let ev_vec = net_vec.forward_simd(&b0.data, &b1.data, engine::nnue::output_bucket(&pos));

        assert_eq!(ev_mmap, ev_vec);
        drop(net_mmap);
        let _ = std::fs::remove_file(&path);
    }
}
