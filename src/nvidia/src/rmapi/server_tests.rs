//! Host tests of the handle database that do not need the oracle record.
use super::client::tests::Table;
use super::client::UserWrites;
use super::client::{ACCESS_DEBUG, ACCESS_DUP_OBJECT};
use super::control_table::ControlMethod;
use super::server::*;
use super::slab::RmAlloc;
use super::status;
use crate::resources::{self, ResourceDescriptor};
use nv_rs_abi::NvStatus;
extern crate std;
use std::vec::Vec;

/// Constructs every class, so that trees the first slice cannot build yet can be used to
/// exercise the destruction order.
struct AnyClass {
    destroyed: Vec<u32>,
}
impl Objects for AnyClass {
    fn construct(
        &mut self,
        _: &ObjectRef,
        _: &'static ResourceDescriptor,
        _: &mut [u8],
        _: &Scope,
    ) -> NvStatus {
        status::OK
    }
    fn destruct(&mut self, object: &ObjectRef) {
        self.destroyed.push(object.handle);
    }
    fn control(&mut self, _: &Caller, _: &ObjectRef, _: &ControlMethod, _: &mut [u8]) -> NvStatus {
        status::NOT_SUPPORTED
    }
}

const CALLER: Caller = Caller {
    owner: 7,
    pid: 0,
    admin: false,
    gpu_access: 0,
    pinned: false,
};
const EMPTY: Table = Table {
    probed: &[],
    attached: &[],
    imex: 0,
};

fn client<const C: usize, const R: usize, A: RmAlloc>(
    server: &mut Server<C, R, A>,
    objects: &mut impl Objects,
) -> u32 {
    let mut request = Alloc {
        root: 0,
        parent: 0,
        new: 0,
        class: 0x41,
        flags: 0,
    };
    assert_eq!(
        server.alloc(&CALLER, &mut request, false, &mut [], objects),
        status::OK
    );
    request.new
}

fn child<const C: usize, const R: usize, A: RmAlloc>(
    server: &mut Server<C, R, A>,
    objects: &mut impl Objects,
    root: u32,
    parent: u32,
    handle: u32,
    class: u32,
) -> NvStatus {
    let size = resources::parameter_size(class, true).unwrap() as usize;
    let mut params = std::vec![0u8; size];
    let mut request = Alloc {
        root,
        parent,
        new: handle,
        class,
        flags: 0,
    };
    server.alloc(&CALLER, &mut request, true, &mut params, objects)
}

/// The tree of the workload's context: device, subdevice, a VA space, a channel group with
/// a context share and two channels carrying engine objects, and memory.
fn workload_tree(server: &mut Server<4, 64>, objects: &mut impl Objects) -> (u32, Vec<Node>) {
    let root = client(server, objects);
    let nodes: Vec<Node> = [
        (root, 0x100, 0x80),
        (0x100, 0x101, 0x2080),
        (0x100, 0x110, 0x90f1),
        (0x100, 0x120, 0x40),
        (0x100, 0x121, 0x3e),
        (0x100, 0x130, 0xa06c),
        (0x130, 0x131, 0x9067),
        (0x130, 0x140, 0xc36f),
        (0x140, 0x141, 0xc3c0),
        (0x140, 0x142, 0xc3b5),
        (0x130, 0x150, 0xc36f),
        (0x150, 0x151, 0xc3b5),
        (0x100, 0x160, 0xa06c),
        (0x160, 0x161, 0xc36f),
        (0x101, 0x170, 0xc361),
    ]
    .into_iter()
    .map(|(parent, handle, class)| {
        assert_eq!(
            child(server, objects, root, parent, handle, class),
            status::OK,
            "{handle:#x}"
        );
        Node::new(parent, handle, class)
    })
    .collect();
    (root, nodes)
}

#[derive(Clone, Copy)]
struct Node {
    parent: u32,
    handle: u32,
    key: (u32, u32),
    high: bool,
}
impl Node {
    fn new(parent: u32, handle: u32, class: u32) -> Self {
        let descriptor = resources::lookup(class).unwrap();
        Self {
            parent,
            handle,
            key: (descriptor.internal_class, handle),
            high: descriptor.free_priority != 0,
        }
    }
}

/// The public algorithm written out directly: clientUpdatePendingFreeList (prepend the
/// target, then recurse into its children in child-map order and its dependants, those
/// for which `depends(dependant, object)`, in dependant-map order, with bMove) and
/// rmclientPostProcessPendingFreeList (each high-priority entry, in list order up to the
/// freed target, is updated again).
fn reference_order(
    nodes: &[Node],
    depends: &dyn Fn(u32, u32) -> bool,
    target: u32,
    target_is_client: bool,
) -> Vec<u32> {
    fn update(
        nodes: &[Node],
        depends: &dyn Fn(u32, u32) -> bool,
        list: &mut Vec<u32>,
        handle: u32,
    ) {
        list.retain(|entry| *entry != handle);
        list.insert(0, handle);
        let mut related: Vec<(bool, &Node)> = nodes
            .iter()
            .filter(|node| node.parent == handle)
            .map(|node| (false, node))
            .collect();
        related.extend(
            nodes
                .iter()
                .filter(|node| depends(node.handle, handle))
                .map(|node| (true, node)),
        );
        related.sort_by_key(|(dependant, node)| (*dependant, node.key));
        for (_, node) in related {
            update(nodes, depends, list, node.handle);
        }
    }
    let mut list = Vec::new();
    update(nodes, depends, &mut list, target);
    let snapshot = list.clone();
    for handle in snapshot {
        if handle == target {
            break;
        }
        if nodes.iter().any(|node| node.handle == handle && node.high) {
            update(nodes, depends, &mut list, handle);
        }
    }
    if target_is_client {
        list.retain(|entry| *entry != target);
    }
    list
}

#[test]
fn destruction_order_follows_the_pending_free_list() {
    for target in [0x100u32, 0x130, 0x140, 0x101, 0] {
        let mut server = std::boxed::Box::new(Server::<4, 64>::new());
        let mut objects = AnyClass {
            destroyed: Vec::new(),
        };
        let (root, nodes) = workload_tree(&mut server, &mut objects);
        let (handle, whole_client) = if target == 0 {
            (root, true)
        } else {
            (target, false)
        };
        let freed = server.free(&CALLER, root, handle, &mut objects);
        assert_eq!(freed.status, status::OK);
        assert_eq!(freed.client, whole_client);
        let mut expected = reference_order(&nodes, &|_, _| false, handle, whole_client);
        if whole_client {
            expected.push(root);
        }
        assert_eq!(objects.destroyed, expected, "target {target:#x}");
        if whole_client {
            assert_eq!((server.client_count(), server.resource_count()), (0, 0));
        } else {
            assert!(server.object(root, handle).is_none());
            assert_eq!(server.resource_count(), nodes.len() - expected.len());
        }
    }
}

/// Constructs every class and takes the dependencies from `depends(dependant, object)` (handles), of the objects of
/// class `owner` only when that is not 0. Records the destruction order and counts the questions asked.
struct Edges<F> {
    depends: F,
    owner: u32,
    asked: core::cell::Cell<usize>,
    destroyed: Vec<u32>,
}
impl<F: Fn(u32, u32) -> bool> Edges<F> {
    fn new(owner: u32, depends: F) -> Self {
        Self {
            depends,
            owner,
            asked: core::cell::Cell::new(0),
            destroyed: Vec::new(),
        }
    }
}
impl<F: Fn(u32, u32) -> bool> Objects for Edges<F> {
    fn construct(
        &mut self,
        _: &ObjectRef,
        _: &'static ResourceDescriptor,
        _: &mut [u8],
        _: &Scope,
    ) -> NvStatus {
        status::OK
    }
    fn destruct(&mut self, object: &ObjectRef) {
        self.destroyed.push(object.handle);
    }
    fn control(&mut self, _: &Caller, _: &ObjectRef, _: &ControlMethod, _: &mut [u8]) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn depends_on(&self, candidate: &ObjectRef, object: &ObjectRef) -> bool {
        self.asked.set(self.asked.get() + 1);
        (self.depends)(candidate.handle, object.handle)
    }
    fn may_have_dependants(&self, object: &ObjectRef) -> bool {
        self.owner == 0 || object.class == self.owner
    }
}

/// The workload's tree with dependencies thrown in at random (an object only depends on one allocated before it, so
/// there is no cycle): whatever is freed, the list has the public algorithm's order, entries that are moved several
/// times and dependants outside the freed subtree included.
#[test]
fn destruction_order_follows_the_pending_free_list_with_dependants() {
    for seed in 0..64u32 {
        let depends = |candidate: u32, object: u32| {
            let mix = (candidate.wrapping_mul(0x9e37_79b1) ^ object.wrapping_mul(0x85eb_ca77))
                .wrapping_add(seed)
                .wrapping_mul(0xc2b2_ae35);
            (0x100..candidate).contains(&object) && (mix >> 16) % 6 == 0
        };
        let mut targets = std::vec![0u32];
        while let Some(target) = targets.pop() {
            let mut server = std::boxed::Box::new(Server::<4, 64>::new());
            let mut objects = Edges::new(0, depends);
            let (root, nodes) = workload_tree(&mut server, &mut objects);
            let (handle, whole_client) = if target == 0 {
                targets.extend(nodes.iter().map(|node| node.handle));
                (root, true)
            } else {
                (target, false)
            };
            let freed = server.free(&CALLER, root, handle, &mut objects);
            assert_eq!(freed.status, status::OK);
            let mut expected = reference_order(&nodes, &depends, handle, whole_client);
            if whole_client {
                expected.push(root);
            }
            assert_eq!(
                objects.destroyed, expected,
                "seed {seed} target {target:#x}"
            );
        }
    }
}

/// A client with one VA space and `count` memory objects that depend on it, allocated from the highest handle down.
fn memory_client<A: RmAlloc>(
    server: &mut Server<4, 0, A>,
    objects: &mut impl Objects,
    count: u32,
) -> (u32, Vec<Node>) {
    let root = client(server, objects);
    let nodes: Vec<Node> = [(root, 0x100, 0x80), (0x100, 0x110, 0x90f1)]
        .into_iter()
        .chain((0..count).rev().map(|n| (0x100, 0x1_0000 + n * 0x11, 0x40)))
        .map(|(parent, handle, class)| {
            assert_eq!(
                child(server, objects, root, parent, handle, class),
                status::OK,
                "{handle:#x}"
            );
            Node::new(parent, handle, class)
        })
        .collect();
    (root, nodes)
}

/// Freeing a VA space that a thousand objects depend on asks each object a few times whether it does, not once for
/// every dependant found: the walk collects the dependants of an object in passes over the table that each find many.
#[test]
fn the_dependants_of_one_object_are_collected_in_a_few_passes() {
    const COUNT: u32 = 1000;
    let mut server = std::boxed::Box::new(Server::<4, 0>::new());
    let mut objects = Edges::new(0x90f1, |candidate, object| {
        object == 0x110 && candidate >= 0x1_0000
    });
    let (root, _) = memory_client(&mut server, &mut objects, COUNT);
    let live = server.resource_count();
    let freed = server.free(&CALLER, root, 0x110, &mut objects);
    assert_eq!(freed.status, status::OK);
    assert_eq!(objects.destroyed.len(), COUNT as usize + 1);
    let asked = objects.asked.get();
    assert!(asked <= 4 * live, "{asked} questions for {live} objects");
}

/// A client with far more children and dependants of one object than one pass of the walk takes along is freed in the
/// public algorithm's order, and nothing is allocated for it.
#[test]
fn a_large_client_is_freed_in_order_without_allocating() {
    let depends = |candidate: u32, object: u32| object == 0x110 && candidate >= 0x1_0000;
    for target in [0u32, 0x100, 0x110] {
        VEC_LIMIT.with(|limit| limit.set(usize::MAX));
        let mut server = std::boxed::Box::new(Server::<4, 0, LimitedAlloc>::new());
        let mut objects = Edges::new(0x90f1, depends);
        let (root, nodes) = memory_client(&mut server, &mut objects, 600);
        let (handle, whole_client) = if target == 0 {
            (root, true)
        } else {
            (target, false)
        };
        VEC_LIMIT.with(|limit| limit.set(0));
        let freed = server.free(&CALLER, root, handle, &mut objects);
        VEC_LIMIT.with(|limit| limit.set(usize::MAX));
        assert_eq!((freed.status, freed.client), (status::OK, whole_client));
        let mut expected = reference_order(&nodes, &depends, handle, whole_client);
        if whole_client {
            expected.push(root);
        }
        assert!(objects.destroyed == expected, "target {target:#x}");
    }
}

/// A chain of dependants that is longer than the walk is deep: the walk lists the freed object and what
/// depends on it, `MAX_WALK_DEPTH` objects in all, and nothing below them.
#[test]
fn the_walk_lists_nothing_below_its_last_level() {
    let handle = |n: u32| 0x1_0000 + n * 0x11;
    let mut server = std::boxed::Box::new(Server::<4, 0>::new());
    let mut objects = Edges::new(0, |candidate, object| {
        object >= handle(0) && candidate == object + 0x11
    });
    let (root, _) = memory_client(&mut server, &mut objects, 20);
    let freed = server.free(&CALLER, root, handle(0), &mut objects);
    assert_eq!(freed.status, status::OK);
    let expected: Vec<u32> = (0..u32::from(MAX_WALK_DEPTH)).rev().map(handle).collect();
    assert_eq!(objects.destroyed, expected);
}

/// What the free of a client costs by its size: `memory` has one VA space with memory objects that depend on it,
/// `channels` a third of its objects each as channels, their engine objects and memory. Timing, so not run by default:
/// `cargo test --release -p nv-rs-core client_free_cost_by_size -- --ignored --nocapture`.
#[test]
#[ignore]
fn client_free_cost_by_size() {
    for size in [1000u32, 2000, 4000, 8000, 16000] {
        let depends = |candidate: u32, object: u32| object == 0x110 && candidate >= 0x1_0000;
        let time = |channels: bool| {
            let mut server = std::boxed::Box::new(Server::<4, 0>::new());
            let mut objects = Edges::new(0x90f1, depends);
            let (memory, channels) = if channels {
                (size / 3, size / 3)
            } else {
                (size, 0)
            };
            let (root, _) = memory_client(&mut server, &mut objects, memory);
            for n in 0..channels {
                for (parent, handle, class) in [
                    (0x100, 0x100_0000 + n, 0xc36f),
                    (0x100_0000 + n, 0x200_0000 + n, 0xc3b5),
                ] {
                    assert_eq!(
                        child(&mut server, &mut objects, root, parent, handle, class),
                        status::OK
                    );
                }
            }
            let start = std::time::Instant::now();
            let freed = server.free(&CALLER, root, root, &mut objects);
            let spent = start.elapsed().as_secs_f64() * 1e3;
            assert_eq!((freed.status, server.resource_count()), (status::OK, 0));
            spent
        };
        std::println!(
            "{size:>6} objects: memory {:9.2} ms, channels {:9.2} ms",
            time(false),
            time(true)
        );
    }
}

#[test]
fn channels_and_groups_go_before_everything_else_of_a_client() {
    let mut server = std::boxed::Box::new(Server::<4, 64>::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let (root, _) = workload_tree(&mut server, &mut objects);
    server.free(&CALLER, root, root, &mut objects);
    let position = |handle: u32| objects.destroyed.iter().position(|h| *h == handle).unwrap();
    // freePriority 1: 0xa06c and 0xc36f. Engine objects go with their channel.
    for early in [
        0x130, 0x140, 0x141, 0x142, 0x150, 0x151, 0x160, 0x161, 0x131,
    ] {
        for late in [0x100, 0x101, 0x110, 0x120, 0x121, 0x170] {
            assert!(position(early) < position(late), "{early:#x} {late:#x}");
        }
    }
    assert!(position(0x141) < position(0x140) && position(0x140) < position(0x130));
    assert_eq!(*objects.destroyed.last().unwrap(), root);
}

/// The channel groups and the channel without a group, in the order the free destroys them.
#[test]
fn high_priority_free_roots_are_the_topmost_groups_and_channels_in_free_order() {
    for target in [0x100u32, 0] {
        let mut server = std::boxed::Box::new(Server::<4, 64>::new());
        let mut objects = AnyClass {
            destroyed: Vec::new(),
        };
        let (root, _) = workload_tree(&mut server, &mut objects);
        // A channel directly below the device, with an engine object.
        for (parent, handle, class) in [(0x100, 0x180, 0xc36f), (0x180, 0x181, 0xc3c0)] {
            assert_eq!(
                child(&mut server, &mut objects, root, parent, handle, class),
                status::OK
            );
        }
        let handle = if target == 0 { root } else { target };
        let resources = server.resource_count();
        let roots = server
            .high_priority_free_roots(Some(CALLER.owner), root, handle, &objects)
            .to_vec();
        assert_eq!(server.resource_count(), resources);
        assert!(objects.destroyed.is_empty());

        assert_eq!(
            server.free(&CALLER, root, handle, &mut objects).status,
            status::OK
        );
        let topmost = [0x130u32, 0x160, 0x180];
        let in_free_order: Vec<u32> = objects
            .destroyed
            .iter()
            .copied()
            .filter(|h| topmost.contains(h))
            .collect();
        assert_eq!(roots.as_slice(), in_free_order, "target {target:#x}");
        assert_eq!(roots.len(), 3);
        // Each of them, with its subtree, goes before the memory and the VA space.
        let position = |h: u32| objects.destroyed.iter().position(|d| *d == h).unwrap();
        for early in [
            0x130, 0x131, 0x140, 0x141, 0x150, 0x160, 0x161, 0x180, 0x181,
        ] {
            for late in [0x110, 0x120, 0x121] {
                assert!(position(early) < position(late), "{early:#x} {late:#x}");
            }
        }
    }

    let mut server = std::boxed::Box::new(Server::<4, 64>::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let (root, _) = workload_tree(&mut server, &mut objects);
    let mut count = |owner: Option<u64>, client: u32, handle: u32| {
        server
            .high_priority_free_roots(owner, client, handle, &objects)
            .len()
    };
    assert_eq!(count(None, root, 0x100), 2);
    // Another file's client: its free would be refused.
    assert_eq!(count(Some(CALLER.owner + 1), root, 0x100), 0);
    // A channel group: only what is below it is passed, and its channels have a high-priority parent.
    assert_eq!(count(None, root, 0x130), 0);
    // A subdevice (no channels below), an unknown handle, an unknown client.
    assert_eq!(count(None, root, 0x101), 0);
    assert_eq!(count(None, root, 0x999), 0);
    assert_eq!(count(None, root ^ 1, root ^ 1), 0);
}

/// The selection is not the scratch list it is found in, which every free rebuilds (a walk of that
/// list across frees read past its end): a caller that frees in this server between the roots
/// frees from a copy, and the copy still names them.
#[test]
fn high_priority_free_roots_outlive_a_free_between_them() {
    let mut server = std::boxed::Box::new(Server::<4, 64>::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let (root, _) = workload_tree(&mut server, &mut objects);
    let roots = server
        .high_priority_free_roots(Some(CALLER.owner), root, 0x100, &objects)
        .to_vec();
    assert!(server.free_object(root, 0x121, &mut objects));
    assert_eq!(roots.as_slice(), [0x130, 0x160]);
    for &h in roots.as_slice() {
        assert!(server.free_object(root, h, &mut objects));
    }
    assert!(server.resource_meta(root, 0x130).is_none());
    assert!(server.resource_meta(root, 0x160).is_none());
}

#[test]
fn high_priority_free_roots_skip_invalidated_dependants() {
    // A second device's channel group depends on the first device's VA space: freeing the first
    // device invalidates the group without freeing it, so it is not passed.
    let mut server = std::boxed::Box::new(Server::<4, 64>::new());
    let mut objects = Dependant {
        dependant: 0x230,
        owner: 0x110,
        controlled: Vec::new(),
    };
    let root = client(&mut server, &mut objects);
    for (parent, handle, class) in [
        (root, 0x100, 0x80),
        (0x100, 0x110, 0x90f1),
        (0x100, 0x130, 0xa06c),
        (root, 0x200, 0x80),
        (0x200, 0x230, 0xa06c),
    ] {
        assert_eq!(
            child(&mut server, &mut objects, root, parent, handle, class),
            status::OK,
            "{handle:#x}"
        );
    }
    let mut roots = server
        .high_priority_free_roots(Some(CALLER.owner), root, root, &objects)
        .to_vec();
    roots.sort();
    // Freeing the whole client frees both groups.
    assert_eq!(roots, [0x130, 0x230]);
    let roots = server.high_priority_free_roots(Some(CALLER.owner), root, 0x100, &objects);
    assert_eq!(roots, [0x130]);
    assert_eq!(
        server.free(&CALLER, root, 0x100, &mut objects).status,
        status::OK
    );
    assert!(server.resource_meta(root, 0x230).is_some());
}

#[test]
fn closing_a_file_frees_only_its_clients() {
    let mut server = std::boxed::Box::new(Server::<4, 64>::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let first = client(&mut server, &mut objects);
    let other = Caller {
        owner: 8,
        pid: 0,
        admin: false,
        gpu_access: 0,
        pinned: false,
    };
    let mut request = Alloc {
        root: 0,
        parent: 0,
        new: 0,
        class: 0x41,
        flags: 0,
    };
    assert_eq!(
        server.alloc(&other, &mut request, false, &mut [], &mut objects),
        status::OK
    );
    assert_eq!(
        child(&mut server, &mut objects, first, first, 0, 0xcb33),
        status::OK
    );
    assert_eq!(server.close_owner(7, &mut objects), 1);
    assert!(!server.client_exists(first));
    assert!(server.client_exists(request.new));
    assert_eq!(server.resource_count(), 0);
    assert_eq!(server.close_owner(7, &mut objects), 0);
}

#[test]
fn object_table_without_classes_has_only_the_client() {
    let mut server = std::boxed::Box::new(Server::<2, 4>::new());
    let mut request = Alloc {
        root: 0,
        parent: 0,
        new: 0,
        class: 0x41,
        flags: 0,
    };
    assert_eq!(
        server.alloc(&CALLER, &mut request, false, &mut [], &mut NoObjects),
        status::OK
    );
    let root = request.new;
    let mut device = Alloc {
        root,
        parent: root,
        new: 0,
        class: 0x80,
        flags: 0,
    };
    let mut params = [0u8; 56];
    assert_eq!(
        server.alloc(&CALLER, &mut device, true, &mut params, &mut NoObjects),
        status::NOT_SUPPORTED
    );
    // The handle was assigned before the constructor ran, as in the original.
    assert_eq!(device.new, RESOURCE_HANDLE_BASE);
    assert_eq!(server.resource_count(), 0);
    // A client command without a body, and a full client table.
    let control = Control {
        client: root,
        object: root,
        cmd: 0xd01,
        flags: 0,
        params_size: 12,
        pointer_nonnull: true,
    };
    assert_eq!(
        server.control_plan(&CALLER, &control),
        ControlPlan::Copy(12)
    );
    assert_eq!(
        server.control(
            &CALLER,
            &control,
            &mut [0; 12],
            &EMPTY,
            &mut NoObjects,
            &mut UserWrites::default()
        ),
        status::NOT_SUPPORTED
    );
    let mut second = request;
    second.new = 0;
    assert_eq!(
        server.alloc(&CALLER, &mut second, false, &mut [], &mut NoObjects),
        status::OK
    );
    let mut third = request;
    third.new = 0;
    assert_eq!(
        server.alloc(&CALLER, &mut third, false, &mut [], &mut NoObjects),
        status::INSUFFICIENT_RESOURCES
    );
}

#[test]
fn control_table_lookup() {
    let probed = control_info(0x214).unwrap();
    assert_eq!(
        (probed.param_size, probed.flags, probed.handler),
        (384, 0x109, 19633)
    );
    assert_eq!(control_info(0x20800102).unwrap().param_size, 564);
    assert!(control_info(0x2ff).is_none());
    assert!(control_info(0x101).is_none());
    assert!(is_null_command(0x20800000) && !is_null_command(0x101));
}

/// Constructs every class, makes `dependant` depend on `owner` (so freeing `owner`
/// invalidates `dependant` without freeing it) and records which objects reach `control`.
struct Dependant {
    dependant: u32,
    owner: u32,
    controlled: Vec<u32>,
}
impl Objects for Dependant {
    fn construct(
        &mut self,
        _: &ObjectRef,
        _: &'static ResourceDescriptor,
        _: &mut [u8],
        _: &Scope,
    ) -> NvStatus {
        status::OK
    }
    fn destruct(&mut self, _: &ObjectRef) {}
    fn control(
        &mut self,
        _: &Caller,
        object: &ObjectRef,
        _: &ControlMethod,
        _: &mut [u8],
    ) -> NvStatus {
        self.controlled.push(object.handle);
        status::OK
    }
    fn depends_on(&self, candidate: &ObjectRef, object: &ObjectRef) -> bool {
        candidate.handle == self.dependant && object.handle == self.owner
    }
}

#[test]
fn control_target_reports_missing_then_lost_before_dispatch() {
    const DEVICE: u32 = 0x100;
    const SUBDEVICE: u32 = 0x101;
    const SPACE: u32 = 0x110;
    // A command the subdevice class exports, with 564-byte parameters.
    const CMD: u32 = 0x2080_0102;
    let mut server = std::boxed::Box::new(Server::<4, 64>::new());
    let mut objects = Dependant {
        dependant: SUBDEVICE,
        owner: SPACE,
        controlled: Vec::new(),
    };
    let mut request = Alloc {
        root: 0,
        parent: 0,
        new: 0,
        class: 0x41,
        flags: 0,
    };
    assert_eq!(
        server.alloc(&CALLER, &mut request, false, &mut [], &mut objects),
        status::OK
    );
    let root = request.new;
    for (parent, handle, class) in [
        (root, DEVICE, 0x80),
        (DEVICE, SUBDEVICE, 0x2080),
        (DEVICE, SPACE, 0x90f1),
    ] {
        let size = resources::parameter_size(class, true).unwrap() as usize;
        let mut params = std::vec![0u8; size];
        let mut alloc = Alloc {
            root,
            parent,
            new: handle,
            class,
            flags: 0,
        };
        assert_eq!(
            server.alloc(&CALLER, &mut alloc, true, &mut params, &mut objects),
            status::OK,
            "{handle:#x}"
        );
    }
    let control = |server: &mut Server<4, 64>, objects: &mut Dependant, object: u32| {
        let request = Control {
            client: root,
            object,
            cmd: CMD,
            flags: 0,
            params_size: 564,
            pointer_nonnull: true,
        };
        server.control(
            &CALLER,
            &request,
            &mut [0; 564],
            &EMPTY,
            objects,
            &mut UserWrites::default(),
        )
    };
    // A live object reaches the class; an unknown handle does not.
    assert_eq!(control(&mut server, &mut objects, SUBDEVICE), status::OK);
    assert_eq!(
        control(&mut server, &mut objects, 0xcafe_0001),
        status::OBJECT_NOT_FOUND
    );
    // The client's root passes the lookup and fails only at the method lookup.
    assert_eq!(
        control(&mut server, &mut objects, root),
        status::NOT_SUPPORTED
    );
    // Freeing the space invalidates its dependant, which keeps its handle but is lost.
    assert_eq!(
        server.free(&CALLER, root, SPACE, &mut objects).status,
        status::OK
    );
    assert!(server.object(root, SUBDEVICE).is_some());
    assert_eq!(
        control(&mut server, &mut objects, SUBDEVICE),
        status::RESOURCE_LOST
    );
    assert_eq!(
        control(&mut server, &mut objects, SPACE),
        status::OBJECT_NOT_FOUND
    );
    assert_eq!(objects.controlled, [SUBDEVICE]);
}

fn client_for<const C: usize, const R: usize>(
    server: &mut Server<C, R>,
    objects: &mut AnyClass,
    caller: &Caller,
) -> u32 {
    let mut request = Alloc {
        root: 0,
        parent: 0,
        new: 0,
        class: 0x41,
        flags: 0,
    };
    assert_eq!(
        server.alloc(caller, &mut request, false, &mut [], objects),
        status::OK
    );
    request.new
}

fn marked_client_pids<const C: usize, const R: usize>(
    server: &mut Server<C, R>,
    handles: &[u32],
) -> Vec<u32> {
    for &handle in handles {
        server.mark_pid_client(handle, None);
    }
    let mut params = std::vec![0xa5; super::pid_info::GET_PIDS_PARAMS];
    server.finish_pid_query(&mut params, |pid| pid);
    let count = crate::le::idx::u32(&params, 8) as usize;
    assert!(params[12 + 4 * count..].iter().all(|&b| b == 0xa5));
    (0..count)
        .map(|i| crate::le::idx::u32(&params, 12 + 4 * i))
        .collect()
}

#[test]
fn get_pids_follows_client_creation_across_slot_and_handle_reuse() {
    let mut server = Server::<4, 64>::new();
    let add = |server: &mut Server<4, 64>, handle, pid| {
        let who = Caller { pid, ..CALLER };
        assert_eq!(
            alloc_as(server, &mut NoObjects, &who, (handle, 0, 0, 0x41), &mut []),
            (status::OK, handle)
        );
    };
    let [a, b, c, d] = [0xc1d0_0040, 0xc1d0_0030, 0xc1d0_0020, 0xc1d0_0010];
    for (handle, pid) in [(a, 40), (b, 10), (c, 30), (d, 20)] {
        add(&mut server, handle, pid);
    }
    // With all four slots in use, the replacement takes the middle slot and the old
    // handle, but joins the end of the list and inherits no pending match.
    server.mark_pid_client(b, None);
    assert!(server.free_client_by_handle(b, &mut NoObjects));
    add(&mut server, b, 50);
    assert_eq!(marked_client_pids(&mut server, &[d, a, c]), [40, 30, 20]);
    assert_eq!(
        marked_client_pids(&mut server, &[b, c, a, d, b]),
        [40, 30, 20, 50]
    );

    // Remove the head and tail, then append again.
    assert!(server.free_client_by_handle(a, &mut NoObjects));
    assert!(server.free_client_by_handle(b, &mut NoObjects));
    add(&mut server, a, 60);
    assert_eq!(marked_client_pids(&mut server, &[a, d, c]), [30, 20, 60]);
    assert_eq!(server.close_owner(CALLER.owner, &mut NoObjects), 3);
    assert!(marked_client_pids(&mut server, &[]).is_empty());
    add(&mut server, d, 70);
    assert_eq!(marked_client_pids(&mut server, &[d]), [70]);
    assert!(server.free_client_by_handle(d, &mut NoObjects));
    add(&mut server, b, 80);
    assert_eq!(marked_client_pids(&mut server, &[b]), [80]);
}

#[test]
fn get_pids_clears_matches_beyond_the_result_limit() {
    let mut server = Server::<0, 0>::new();
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let limit = super::pid_info::GET_PIDS_MAX as u32;
    let mut handles: Vec<_> = (1..=limit + 1)
        .map(|pid| client_for(&mut server, &mut objects, &Caller { pid, ..CALLER }))
        .collect();
    handles.reverse();
    assert_eq!(
        marked_client_pids(&mut server, &handles),
        (1..=limit).collect::<Vec<_>>()
    );
    assert!(marked_client_pids(&mut server, &[]).is_empty());
    assert_eq!(marked_client_pids(&mut server, &handles[..1]), [limit + 1]);
}

fn escape_top(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn gsp_forwarding_needs_the_callers_own_client() {
    let mut node = std::boxed::Box::new(super::node::ControlNode::<4, 16>::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let other = Caller { owner: 8, ..CALLER };
    let mine = client_for(&mut node.server, &mut objects, &CALLER);
    let theirs = client_for(&mut node.server, &mut objects, &other);
    // NV_ESC_RM_CONTROL: hClient, hObject, cmd, flags, params, params_size, status.
    let control = |client: u32| escape_top(&[client, 0xcaf0_0001, 0x2080_0102, 0, 0, 0, 0, 0]);
    assert!(node.gsp_forward_allowed(&CALLER, 0x2a, &control(mine)));
    assert!(!node.gsp_forward_allowed(&CALLER, 0x2a, &control(theirs)));
    assert!(!node.gsp_forward_allowed(&CALLER, 0x2a, &control(0xdead_beef)));
    // An administrator still has to come through the client's own file to skip execute_full.
    let admin = Caller {
        admin: true,
        ..CALLER
    };
    assert!(!node.gsp_forward_allowed(&admin, 0x2a, &control(theirs)));
    // Stock's CPU-RM asks GSP-RM for its RC error list only for an administrator or, with MIG in use, a client with
    // the MIG monitor capability. This route does not know the MIG state, so only an administrator passes here.
    for cmd in [0x2080_2205, 0x2080_2213] {
        let top = escape_top(&[mine, 0xcaf0_0001, cmd, 0, 0, 0, 0, 0]);
        assert!(!node.gsp_forward_allowed(&CALLER, 0x2a, &top));
        assert!(node.gsp_forward_allowed(&admin, 0x2a, &top));
    }
    for escape in [0x29, 0x2b, 0x57] {
        let top = escape_top(&[theirs, theirs, 0x1000, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert!(!node.gsp_forward_allowed(&CALLER, escape, &top));
    }
    assert!(!node.gsp_forward_allowed(&CALLER, 0x2a, &[0u8; 3]));
}

#[test]
fn gsp_dup_forwarding_follows_the_dup_share_policy() {
    let mut node = std::boxed::Box::new(super::node::ControlNode::<4, 16>::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let caller = Caller { pid: 100, ..CALLER };
    let other = Caller {
        owner: 8,
        pid: 200,
        ..CALLER
    };
    let mine = client_for(&mut node.server, &mut objects, &caller);
    let theirs = client_for(&mut node.server, &mut objects, &other);
    // NV_ESC_RM_DUP_OBJECT: hClient, hParent, hObject, hClientSrc, hObjectSrc, flags, status.
    let dup = |src_client: u32, src_object: u32| {
        escape_top(&[mine, mine, 0, src_client, src_object, 0, 0])
    };
    // Source in the caller's own client, or from the same process.
    assert!(node.gsp_forward_allowed(&caller, 0x34, &dup(mine, 0x1234)));
    let same_pid = Caller {
        owner: 9,
        pid: 200,
        ..CALLER
    };
    let third = client_for(&mut node.server, &mut objects, &same_pid);
    let mut top = dup(theirs, 0x1234);
    top[..4].copy_from_slice(&third.to_le_bytes());
    top[4..8].copy_from_slice(&third.to_le_bytes());
    assert!(node.gsp_forward_allowed(&same_pid, 0x34, &top));
    // Another process's client is refused unless the caller is an administrator or the
    // object was shared with NV_ESC_RM_SHARE.
    assert!(!node.gsp_forward_allowed(&caller, 0x34, &dup(theirs, 0x1234)));
    let admin = Caller {
        admin: true,
        ..caller
    };
    assert!(node.gsp_forward_allowed(&admin, 0x34, &dup(theirs, 0x1234)));
    let shared = 0xcb33_0001;
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let size = resources::parameter_size(0xcb33, true).unwrap() as usize;
    let mut params = std::vec![0u8; size];
    let mut request = Alloc {
        root: theirs,
        parent: theirs,
        new: shared,
        class: 0xcb33,
        flags: 0,
    };
    assert_eq!(
        node.server
            .alloc(&other, &mut request, true, &mut params, &mut objects),
        status::OK
    );
    assert!(!node.gsp_forward_allowed(&caller, 0x34, &dup(theirs, shared)));
    // RS_SHARE_TYPE_PID names no process: whatever its target, it shares with the owner's own process only
    // (`cliresShareCallback_IMPL`), so the caller's process stays refused
    assert_eq!(
        node.server
            .share_resource(&other, theirs, shared, 100, 4, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(!node.gsp_forward_allowed(&caller, 0x34, &dup(theirs, shared)));
    assert_eq!(
        node.server
            .share_resource(&other, theirs, shared, 0, 1, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(node.gsp_forward_allowed(&caller, 0x34, &dup(theirs, shared)));
    // Too short to carry the source handles.
    assert!(!node.gsp_forward_allowed(&caller, 0x34, &dup(theirs, shared)[..16]));
}

#[test]
fn a_client_share_lets_only_the_named_client_dup() {
    let mut node = std::boxed::Box::new(super::node::ControlNode::<4, 16>::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let caller = Caller { pid: 100, ..CALLER };
    let other = Caller {
        owner: 8,
        pid: 200,
        ..CALLER
    };
    let mine = client_for(&mut node.server, &mut objects, &caller);
    let second = client_for(&mut node.server, &mut objects, &caller);
    let theirs = client_for(&mut node.server, &mut objects, &other);
    let dup = |dst: u32| escape_top(&[dst, dst, 0, theirs, 0xcb33_0001, 0, 0]);
    let size = resources::parameter_size(0xcb33, true).unwrap() as usize;
    let mut params = std::vec![0u8; size];
    let mut request = Alloc {
        root: theirs,
        parent: theirs,
        new: 0xcb33_0001,
        class: 0xcb33,
        flags: 0,
    };
    assert_eq!(
        node.server
            .alloc(&other, &mut request, true, &mut params, &mut objects),
        status::OK
    );
    // RS_SHARE_TYPE_CLIENT (3) names a live client; a handle that is no client is refused.
    assert_eq!(
        node.server.share_resource(
            &other,
            theirs,
            0xcb33_0001,
            0xc1d0_7777,
            3,
            0,
            ACCESS_DUP_OBJECT
        ),
        status::INVALID_OBJECT_HANDLE
    );
    assert!(!node.gsp_forward_allowed(&caller, 0x34, &dup(mine)));
    assert_eq!(
        node.server
            .share_resource(&other, theirs, 0xcb33_0001, mine, 3, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    // Only the named client may dup it, not another client of the same process.
    assert!(node.gsp_forward_allowed(&caller, 0x34, &dup(mine)));
    assert!(!node.gsp_forward_allowed(&caller, 0x34, &dup(second)));
    // With no destination client named (modeset's requester check), a CLIENT policy admits no one.
    assert!(!node.server.may_dup_from(&caller, 0, theirs, 0xcb33_0001));
    // A revoke withdraws it.
    assert_eq!(
        node.server
            .share_resource(&other, theirs, 0xcb33_0001, mine, 3, 1, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(!node.gsp_forward_allowed(&caller, 0x34, &dup(mine)));
}
#[test]
fn may_share_follows_the_dup_share_policy() {
    let mut server = std::boxed::Box::new(Server::<4, 64>::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let creator = Caller {
        pid: 4242,
        ..CALLER
    };
    let mut request = Alloc {
        root: 0,
        parent: 0,
        new: 0,
        class: 0x41,
        flags: 0,
    };
    assert_eq!(
        server.alloc(&creator, &mut request, false, &mut [], &mut objects),
        status::OK
    );
    let root = request.new;
    assert_eq!(
        child(&mut server, &mut objects, root, root, 0x200, 0xcb33),
        status::OK
    );
    let stranger = Caller {
        owner: 8,
        pid: 99,
        ..CALLER
    };
    // owner, same process, admin
    assert_eq!(server.may_share(&CALLER, root, 0x200), Ok(()));
    let same_pid = Caller {
        pid: 4242,
        ..stranger
    };
    assert_eq!(server.may_share(&same_pid, root, 0x200), Ok(()));
    let admin = Caller {
        admin: true,
        ..stranger
    };
    assert_eq!(server.may_share(&admin, root, 0x200), Ok(()));
    // anyone else is refused; a missing object is reported first
    assert_eq!(
        server.may_share(&stranger, root, 0x200),
        Err(status::INSUFFICIENT_PERMISSIONS)
    );
    assert_eq!(
        server.may_share(&stranger, root, 0x201),
        Err(status::OBJECT_NOT_FOUND)
    );
    let pid_zero = Caller { pid: 0, ..stranger };
    assert_eq!(
        server.may_share(&pid_zero, root, 0x200),
        Err(status::INSUFFICIENT_PERMISSIONS)
    );
    // NV_ESC_RM_SHARE (rs_access.h: action 0 = share, NVBIT(0) = revoke; type 1 = ALL, 4 = PID)
    // a PID policy whose target is the stranger's PID, then to everyone, then revoked: the PID policy shares only
    // with the owner's own process, its target is never read (`cliresShareCallback_IMPL`)
    assert_eq!(
        server.share_resource(&CALLER, root, 0x200, 99, 4, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert_eq!(
        server.may_share(&stranger, root, 0x200),
        Err(status::INSUFFICIENT_PERMISSIONS)
    );
    assert_eq!(
        server.may_share(
            &Caller {
                pid: 100,
                ..stranger
            },
            root,
            0x200
        ),
        Err(status::INSUFFICIENT_PERMISSIONS)
    );
    assert_eq!(
        server.share_resource(&CALLER, root, 0x200, 0, 1, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert_eq!(
        server.may_share(
            &Caller {
                pid: 100,
                ..stranger
            },
            root,
            0x200
        ),
        Ok(())
    );
    assert_eq!(
        server.share_resource(&CALLER, root, 0x200, 0, 1, 1, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert_eq!(
        server.may_share(&stranger, root, 0x200),
        Err(status::INSUFFICIENT_PERMISSIONS)
    );
    // An invalid action is refused and changes nothing; a PID policy takes any
    // target, 0 included, and grants no other process.
    assert_eq!(
        server.share_resource(&CALLER, root, 0x200, 0, 1, 8, ACCESS_DUP_OBJECT),
        status::INVALID_ARGUMENT
    );
    assert_eq!(
        server.share_resource(&CALLER, root, 0x200, 0, 4, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert_eq!(
        server.may_share(&stranger, root, 0x200),
        Err(status::INSUFFICIENT_PERMISSIONS)
    );
    // a type of RS_SHARE_TYPE_MAX (8) or above is refused (`serverShareResourceAccess`)
    assert_eq!(
        server.share_resource(&CALLER, root, 0x200, 0, 99, 0, ACCESS_DUP_OBJECT),
        status::INVALID_ARGUMENT
    );
    // a composed REQUIRE (0x6) withholds the list's grants from a caller it does not match: a PID requirement admits
    // only the owner's process; a composed REQUIRE revoke (0x7) takes it out again. COMPOSE (0x4, 0x5) adds and
    // revokes policies, RS_SHARE_TYPE_CLIENT (3) included.
    assert_eq!(
        server.share_resource(&CALLER, root, 0x200, 0, 1, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert_eq!(server.may_share(&stranger, root, 0x200), Ok(()));
    assert_eq!(
        server.share_resource(&CALLER, root, 0x200, 99, 4, 6, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert_eq!(
        server.may_share(&stranger, root, 0x200),
        Err(status::INSUFFICIENT_PERMISSIONS)
    );
    assert_eq!(
        server.share_resource(&CALLER, root, 0x200, 99, 4, 7, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert_eq!(
        server.share_resource(&CALLER, root, 0x200, 0, 99, 1, ACCESS_DUP_OBJECT),
        status::INVALID_ARGUMENT
    );
    assert_eq!(server.may_share(&stranger, root, 0x200), Ok(()));
    assert_eq!(
        server.share_resource(&CALLER, root, 0x200, 0, 1, 1, ACCESS_DUP_OBJECT),
        status::OK
    );
    // Sharing to a nonexistent client is refused.
    assert_eq!(
        server.share_resource(&CALLER, root, 0x200, 0xc1d0_9999, 3, 4, ACCESS_DUP_OBJECT),
        status::INVALID_OBJECT_HANDLE
    );
    // Allocate destination client 0xc1d0_9999 owned by `stranger`.
    let mut dst_req = Alloc {
        root: 0xc1d0_9999,
        parent: 0,
        new: 0,
        class: 0x41,
        flags: 0,
    };
    assert_eq!(
        server.alloc(&stranger, &mut dst_req, false, &mut [], &mut objects),
        status::OK
    );
    assert_eq!(
        server.share_resource(&CALLER, root, 0x200, 0xc1d0_9999, 3, 4, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, 0xc1d0_9999, root, 0x200));
    assert!(!server.may_dup_from(&stranger, 0xc1d0_8888, root, 0x200));
    // Freeing 0xc1d0_9999 removes incoming CLIENT grants so handle reuse cannot inherit them.
    assert!(server.free_client_by_handle(0xc1d0_9999, &mut objects));
    assert_eq!(
        server.alloc(&stranger, &mut dst_req, false, &mut [], &mut objects),
        status::OK
    );
    assert!(!server.may_dup_from(&stranger, 0xc1d0_9999, root, 0x200));
    // Re-grant and revoke via COMPOSE|REVOKE (5).
    assert_eq!(
        server.share_resource(&CALLER, root, 0x200, 0xc1d0_9999, 3, 4, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, 0xc1d0_9999, root, 0x200));
    assert_eq!(
        server.share_resource(&CALLER, root, 0x200, 0xc1d0_9999, 3, 5, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(!server.may_dup_from(&stranger, 0xc1d0_9999, root, 0x200));
    // Composed PID grants keep no PIDs: a process that later holds a PID named in one is not shared with.
    assert_eq!(
        server.share_resource(&CALLER, root, 0x200, 99, 4, 4, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert_eq!(
        server.share_resource(&CALLER, root, 0x200, 100, 4, 4, ACCESS_DUP_OBJECT),
        status::OK
    );
    for pid in [99, 100] {
        assert_eq!(
            server.may_share(&Caller { pid, ..stranger }, root, 0x200),
            Err(status::INSUFFICIENT_PERMISSIONS)
        );
    }
    assert_eq!(
        server.share_resource(&CALLER, root, 0x200, 99, 4, 5, ACCESS_DUP_OBJECT),
        status::OK
    );
    // Inherited CLIENT share policy honors access_mask revocation and client teardown. 0x200's own list is modified,
    // so it no longer inherits: a sibling that never shared answers with the client's list.
    assert_eq!(
        child(&mut server, &mut objects, root, root, 0x201, 0xcb33),
        status::OK
    );
    let set_share =
        |srv: &mut Server<4, 64>, objs: &mut AnyClass, target: u32, mask: u32, action: u8| {
            let mut p = [0u8; 12];
            p[0..4].copy_from_slice(&target.to_le_bytes());
            p[4..8].copy_from_slice(&mask.to_le_bytes());
            p[8..10].copy_from_slice(&3u16.to_le_bytes());
            p[10] = action;
            srv.control(
                &CALLER,
                &Control {
                    client: root,
                    object: root,
                    cmd: 0xd04,
                    flags: 0,
                    params_size: 12,
                    pointer_nonnull: true,
                },
                &mut p,
                &EMPTY,
                objs,
                &mut UserWrites::default(),
            )
        };
    assert_eq!(
        set_share(&mut server, &mut objects, 0xc1d0_8888, 0xffff_ffff, 4),
        status::INVALID_OBJECT_HANDLE
    );
    assert!(!server.may_dup_from(&stranger, 0xc1d0_8888, root, 0x201));
    assert_eq!(
        set_share(&mut server, &mut objects, 0xc1d0_9999, 0xffff_ffff, 4),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, 0xc1d0_9999, root, 0x201));
    assert_eq!(
        set_share(&mut server, &mut objects, 0xc1d0_9999, 0xffff_ffff, 5),
        status::OK
    );
    assert!(!server.may_dup_from(&stranger, 0xc1d0_9999, root, 0x201));
    assert_eq!(
        set_share(&mut server, &mut objects, 0xc1d0_9999, 1, 4),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, 0xc1d0_9999, root, 0x201));
    assert!(server.free_client_by_handle(0xc1d0_9999, &mut objects));
    assert_eq!(
        server.alloc(&stranger, &mut dst_req, false, &mut [], &mut objects),
        status::OK
    );
    assert!(!server.may_dup_from(&stranger, 0xc1d0_9999, root, 0x201));
    // RS_SHARE_TYPE_SMC_PARTITION (5) is not a PID share: without MIG it grants what a GPU policy does, a dup under
    // the source's device (gpu_resource.c:190-198), and `may_share` has no destination parent
    assert_eq!(
        server.share_resource(&CALLER, root, 0x200, 7, 5, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert_eq!(
        server.may_share(&stranger, root, 0x200),
        Err(status::INSUFFICIENT_PERMISSIONS)
    );
}

/// Controls a Turing-Blackwell GPU answers in nvdriver's own server although the object is
/// mirrored in GSP-RM. 0x20800195 (GET_COMPUTE_POLICY_CONFIG) is a CPU-RM control in 580.178.04
/// (flags 0x10b, no ROUTE_TO_PHYSICAL); GSP-RM answered it with 0x57 on an A100 and cuInit
/// returned 100.
#[test]
fn host_controls_stay_local_across_gsp_session_abis() {
    for cmd in [
        0x0080_1308,
        0x0080_1401,
        0x0080_1402,
        0x0080_180d,
        0x2080_183c,
        0x2080_0195,
        0x2080_01a3,
    ] {
        assert!(gsp_host_side_control(cmd), "{cmd:#x}");
    }
    let flags = control_info(0x2080_0195).unwrap().flags;
    assert_eq!(flags & 0x40, 0, "no ROUTE_TO_PHYSICAL");
    let fabric_flags = control_info(0x2080_01a3).unwrap().flags;
    assert_eq!(
        fabric_flags & 0x40,
        0,
        "0x208001a3 has no ROUTE_TO_PHYSICAL"
    );
    // DMA_GET_CAPS is a CPU-RM control too (`_nv022162rm`): stock answers 0x19 on AD106M, GSP-RM 0x18
    assert_eq!(control_info(0x0080_180d).unwrap().flags & 0x40, 0);
    assert_eq!(control_info(0x2080_8165).unwrap().flags & 0x40, 0x40);
    assert!(!gsp_host_side_control(0x2080_8165));
    assert!(!gsp_host_side_control(0x2080_1303));
    assert!(!gsp_host_side_control(0x90e6_0102));

    // The GSP-RM escape fallback must never forward host-side 0x2a controls (including 0x2080_01a3)
    // when an active GSP session exists; short (< 12 B) buffers stay governed by ownership alone.
    let mut node = std::boxed::Box::new(super::node::ControlNode::<4, 16>::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let mine = client_for(&mut node.server, &mut objects, &CALLER);
    for host_cmd in GSP_HOST_SIDE_CONTROLS {
        let top = escape_top(&[mine, 0xcaf0_0001, host_cmd, 0, 0, 0, 0, 0]);
        assert!(
            !node.gsp_forward_allowed(&CALLER, 0x2a, &top),
            "host-side cmd {host_cmd:#x} must not forward to GSP-RM"
        );
    }
    let normal_top = escape_top(&[mine, 0xcaf0_0001, 0x2080_0102, 0, 0, 0, 0, 0]);
    assert!(node.gsp_forward_allowed(&CALLER, 0x2a, &normal_top));
    let route_to_physical_top = escape_top(&[mine, 0xcaf0_0001, 0x2080_8165, 0, 0, 0, 0, 0]);
    assert!(node.gsp_forward_allowed(&CALLER, 0x2a, &route_to_physical_top));
    assert!(escape_forwards_flat(
        GspAbiVersion::R580,
        0x2a,
        &route_to_physical_top
    ));
    let short_top = escape_top(&[mine, 0xcaf0_0001]);
    assert!(node.gsp_forward_allowed(&CALLER, 0x2a, &short_top));

    // Under Gmc every host-side control stays host-only, and GSS-legacy 0x2080_8165 (bit 15 set,
    // ROUTE_TO_PHYSICAL in 580.178.04) forwards to GSP-RM. Both forwarder checks (ioctl ownership and
    // the flat check the modeset escape also takes) must agree.
    use crate::gpu::{gsp_pointer_controls::escape_forwards_flat, gsp_rpc::GspAbiVersion};
    use crate::rmapi::abi::{self, Abi};
    abi::set_thread_override(Some(Abi::Gmc));
    let got = GSP_HOST_SIDE_CONTROLS.map(|cmd| {
        let top = escape_top(&[mine, 0xcaf0_0001, cmd, 0, 0, 0, 0, 0]);
        (
            cmd,
            node.gsp_forward_allowed(&CALLER, 0x2a, &top),
            escape_forwards_flat(GspAbiVersion::R580, 0x2a, &top),
        )
    });
    let gss_legacy_top = escape_top(&[mine, 0xcaf0_0001, 0x2080_8165, 0, 0, 0, 0, 0]);
    let gss_legacy = (
        node.gsp_forward_allowed(&CALLER, 0x2a, &gss_legacy_top),
        escape_forwards_flat(GspAbiVersion::R580, 0x2a, &gss_legacy_top),
    );
    abi::set_thread_override(None);
    for (cmd, allowed, flat) in got {
        assert!(!allowed, "{cmd:#x} gsp_forward_allowed");
        assert_eq!(flat, allowed, "{cmd:#x} escape_forwards_flat");
    }
    assert_eq!(
        gss_legacy,
        (true, true),
        "0x2080_8165 under Gmc must forward to GSP-RM"
    );
}

/// A user may not take a client handle the driver uses outside this server.
/// Stock registers its internal clients in its one server, so the same request gets
/// INSERT_DUPLICATE_NAME there.
#[test]
fn internal_client_handles_are_reserved() {
    let mut server = std::boxed::Box::new(Server::<8, 64>::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let alloc = |server: &mut Server<8, 64>, objects: &mut AnyClass, root: u32| {
        let mut request = Alloc {
            root,
            parent: 0,
            new: 0,
            class: 0x41,
            flags: 0,
        };
        let st = server.alloc(&CALLER, &mut request, false, &mut [], objects);
        (st, request.new)
    };
    for reserved in [
        INTERNAL_CLIENT_GOLDEN,
        INTERNAL_CLIENT_MODESET_VRAM,
        INTERNAL_CLIENT_HMM_VRAM,
    ] {
        assert_eq!(
            alloc(&mut server, &mut objects, reserved).0,
            status::INSERT_DUPLICATE_NAME,
            "user took internal client {reserved:#x}"
        );
        assert!(!server.client_exists(reserved));
        // the generator never hands one out either
        assert_ne!(
            reserved & !CLIENT_INDEX_MASK,
            CLIENT_HANDLE_BASE,
            "internal client {reserved:#x} is in the generated range"
        );
    }
    // the rest of the stock internal base and generated handles still work (oracle parity)
    assert_eq!(alloc(&mut server, &mut objects, 0xc1e0_0000).0, status::OK);
    let (st, generated) = alloc(&mut server, &mut objects, 0);
    assert_eq!(st, status::OK);
    assert_eq!(generated & !CLIENT_INDEX_MASK, CLIENT_HANDLE_BASE);
}

/// Counts the controls that reach the object layer.
struct Reached(u32);
impl Objects for Reached {
    fn construct(
        &mut self,
        _: &ObjectRef,
        _: &'static ResourceDescriptor,
        _: &mut [u8],
        _: &Scope,
    ) -> NvStatus {
        status::OK
    }
    fn destruct(&mut self, _: &ObjectRef) {}
    fn control(&mut self, _: &Caller, _: &ObjectRef, _: &ControlMethod, _: &mut [u8]) -> NvStatus {
        self.0 += 1;
        status::OK
    }
}

fn alloc_as<O: Objects>(
    server: &mut Server<4, 64>,
    objects: &mut O,
    who: &Caller,
    (root, parent, handle, class): (u32, u32, u32, u32),
    params: &mut [u8],
) -> (NvStatus, u32) {
    let mut request = Alloc {
        root,
        parent,
        new: handle,
        class,
        flags: 0,
    };
    let pointer = !params.is_empty();
    let st = server.alloc(who, &mut request, pointer, params, objects);
    (st, request.new)
}

/// A client of `who` with device 0x100 and subdevice 0x101.
fn subdevice_tree<O: Objects>(server: &mut Server<4, 64>, objects: &mut O, who: &Caller) -> u32 {
    let (st, root) = alloc_as(server, objects, who, (0, 0, 0, 0x41), &mut []);
    assert_eq!(st, status::OK);
    for (parent, handle, class) in [(root, 0x100, 0x80), (0x100, 0x101, 0x2080)] {
        let size = resources::parameter_size(class, true).unwrap() as usize;
        let mut params = std::vec![0u8; size];
        let (st, _) = alloc_as(
            server,
            objects,
            who,
            (root, parent, handle, class),
            &mut params,
        );
        assert_eq!(st, status::OK, "{handle:#x}");
    }
    root
}

fn subdevice_control<O: Objects>(
    server: &mut Server<4, 64>,
    objects: &mut O,
    who: &Caller,
    root: u32,
    cmd: u32,
    size: usize,
) -> NvStatus {
    subdevice_control_bytes(server, objects, who, root, (cmd, size, true), 0).0
}

/// One control of `who` on subdevice 0x101 with `size` bytes filled with `fill`, at a non-NULL pointer when `pointer`:
/// the status and the bytes left behind.
fn subdevice_control_bytes<O: Objects>(
    server: &mut Server<4, 64>,
    objects: &mut O,
    who: &Caller,
    root: u32,
    (cmd, size, pointer): (u32, usize, bool),
    fill: u8,
) -> (NvStatus, Vec<u8>) {
    let control = Control {
        client: root,
        object: 0x101,
        cmd,
        flags: 0,
        params_size: size as u32,
        pointer_nonnull: pointer,
    };
    let mut params = std::vec![fill; size];
    let st = server.control(
        who,
        &control,
        &mut params,
        &EMPTY,
        objects,
        &mut UserWrites::default(),
    );
    (st, params)
}

// The native control path applies the RMCTRL flags (`rmControlValidateClientPrivilegeAccess`):
// 0x2080012b PROMOTE_CTX is PRIVILEGED (0x10244) and 0x2080012c EVICT_CTX is kernel-only (0x1c240).
#[test]
fn native_control_refuses_privileged_and_kernel_only_controls_to_users() {
    let mut server = Server::<4, 64>::new();
    let mut objects = Reached(0);
    let root = subdevice_tree(&mut server, &mut objects, &CALLER);
    for (cmd, size) in [(0x2080_012b, 560), (0x2080_012c, 20)] {
        assert_eq!(
            subdevice_control(&mut server, &mut objects, &CALLER, root, cmd, size),
            status::INSUFFICIENT_PERMISSIONS,
            "{cmd:#x}"
        );
    }
    assert_eq!(objects.0, 0, "no refused control reaches the object layer");
}

#[test]
fn native_control_returns_not_supported_for_an_internal_method() {
    let mut server = Server::<4, 64>::new();
    let mut objects = Reached(0);
    let root = subdevice_tree(&mut server, &mut objects, &CALLER);
    // This method's only flag is INTERNAL (0x80).
    assert_eq!(
        subdevice_control(&mut server, &mut objects, &CALLER, root, 0x2080_0a02, 16),
        status::NOT_SUPPORTED
    );
}

// NV2080_CTRL_CMD_INTERNAL_DISPLAY_GET_STATIC_INFO (0x20800a01, 36 B in 580.178.04),
// NV2080_CTRL_CMD_INTERNAL_DISPLAY_GET_IP_VERSION (0x20800a4b, 4 B) and
// NV2080_CTRL_CMD_INTERNAL_DISPLAY_ACPI_SUBSYSTEM_ACTIVATED (0x20800af0, no parameters) are ROUTE_TO_PHYSICAL |
// INTERNAL (0xc0, `g_subdevice_nvoc.c`). Stock answers a caller outside RM in `_rmapiRmControl` (size: 0x1f) and then
// in `serverControl_ValidateCookie` (`_nv056312rm` +0x65: INTERNAL without `bInternal`: 0x56), on every chip, before
// the physical handler runs and before anything is copied in or out.
#[test]
fn display_internal_controls_are_refused_to_callers_outside_rm_as_stock() {
    let mut server = Server::<4, 64>::new();
    let mut objects = Reached(0);
    let root = subdevice_tree(&mut server, &mut objects, &CALLER);
    let admin = Caller {
        admin: true,
        ..CALLER
    };
    for (cmd, size) in [(0x2080_0a01, 36), (0x2080_0a4b, 4), (0x2080_0af0, 0)] {
        assert_eq!(control_info(cmd).unwrap().flags, 0xc0, "{cmd:#x}");
        assert_eq!(
            control_info(cmd).unwrap().param_size,
            size as u32,
            "{cmd:#x}"
        );
        for who in [&CALLER, &admin] {
            let (st, bytes) = subdevice_control_bytes(
                &mut server,
                &mut objects,
                who,
                root,
                (cmd, size, size != 0),
                0xa5,
            );
            assert_eq!(st, status::NOT_SUPPORTED, "{cmd:#x}");
            assert!(
                bytes.iter().all(|&b| b == 0xa5),
                "{cmd:#x}: nothing written"
            );
            // A size that is not the exported one, or a pointer without a size: INVALID_ARGUMENT first.
            let (st, bytes) = subdevice_control_bytes(
                &mut server,
                &mut objects,
                who,
                root,
                (cmd, size + 4, true),
                0xa5,
            );
            assert_eq!(st, status::INVALID_ARGUMENT, "{cmd:#x} + 4");
            assert!(
                bytes.iter().all(|&b| b == 0xa5),
                "{cmd:#x} + 4: nothing written"
            );
        }
        if size == 0 {
            let (st, _) = subdevice_control_bytes(
                &mut server,
                &mut objects,
                &CALLER,
                root,
                (cmd, 0, true),
                0xa5,
            );
            assert_eq!(
                st,
                status::INVALID_ARGUMENT,
                "{cmd:#x}: pointer without a size"
            );
        }
    }
    assert_eq!(objects.0, 0, "no refused control reaches the object layer");
}

// nvdriver's in-kernel callers pass the INTERNAL check (`ControlMethod::caller_check`); stock refuses them too
// (`Nv04ControlKernel` uses RMAPI_EXTERNAL, `bInternal` false): stock divergence SD-245.
#[test]
fn display_internal_controls_reach_the_object_layer_for_kernel_callers() {
    let mut server = Server::<4, 64>::new();
    let mut objects = Reached(0);
    let kernel = Caller {
        owner: KERNEL_MODESET_OWNER,
        ..CALLER
    };
    let root = subdevice_tree(&mut server, &mut objects, &kernel);
    for (cmd, size) in [(0x2080_0a01, 36), (0x2080_0a4b, 4), (0x2080_0af0, 0)] {
        let (st, _) = subdevice_control_bytes(
            &mut server,
            &mut objects,
            &kernel,
            root,
            (cmd, size, size != 0),
            0xa5,
        );
        assert_eq!(st, status::OK, "{cmd:#x}");
    }
    assert_eq!(objects.0, 3);
}

// NV2080_CTRL_CMD_INTERNAL_PERF_PFM_REQ_HNDLR_DEPENDENCY_CHECK (0x20800a45, no parameters) is ROUTE_TO_PHYSICAL |
// INTERNAL (0xc0) too: NOT_SUPPORTED to every caller outside RM, INVALID_ARGUMENT for parameters, as stock. An
// in-kernel caller passes (stock divergence SD-246).
#[test]
fn pfm_dependency_check_is_refused_to_callers_outside_rm_as_stock() {
    let mut server = Server::<4, 64>::new();
    let mut objects = Reached(0);
    let root = subdevice_tree(&mut server, &mut objects, &CALLER);
    let cmd = 0x2080_0a45;
    assert_eq!(control_info(cmd).unwrap().flags, 0xc0);
    assert_eq!(control_info(cmd).unwrap().param_size, 0);
    let admin = Caller {
        admin: true,
        ..CALLER
    };
    for who in [&CALLER, &admin] {
        let (st, _) =
            subdevice_control_bytes(&mut server, &mut objects, who, root, (cmd, 0, false), 0xa5);
        assert_eq!(st, status::NOT_SUPPORTED);
        for (size, pointer) in [(0, true), (4, true)] {
            let (st, bytes) = subdevice_control_bytes(
                &mut server,
                &mut objects,
                who,
                root,
                (cmd, size, pointer),
                0xa5,
            );
            assert_eq!(st, status::INVALID_ARGUMENT, "{size}");
            assert!(bytes.iter().all(|&b| b == 0xa5), "{size}: nothing written");
        }
    }
    assert_eq!(objects.0, 0, "no refused control reaches the object layer");
    let kernel = Caller {
        owner: KERNEL_MODESET_OWNER,
        ..CALLER
    };
    let mut server = Server::<4, 64>::new();
    let root = subdevice_tree(&mut server, &mut objects, &kernel);
    let (st, _) = subdevice_control_bytes(
        &mut server,
        &mut objects,
        &kernel,
        root,
        (cmd, 0, false),
        0xa5,
    );
    assert_eq!(st, status::OK);
    assert_eq!(objects.0, 1);
}

#[test]
fn native_control_keeps_non_privileged_admin_and_kernel_controls() {
    let mut server = Server::<4, 64>::new();
    let mut objects = Reached(0);
    let root = subdevice_tree(&mut server, &mut objects, &CALLER);
    // NON_PRIVILEGED (0x48) for a user.
    assert_eq!(
        subdevice_control(&mut server, &mut objects, &CALLER, root, 0x2080_0112, 12),
        status::OK
    );
    let admin = Caller {
        admin: true,
        ..CALLER
    };
    // PRIVILEGED for an administrator.
    assert_eq!(
        subdevice_control(&mut server, &mut objects, &admin, root, 0x2080_012b, 560),
        status::OK
    );
    assert_eq!(objects.0, 2);
}

// A control with an access right (RS_ACCESS_NICE, 0x2) needs admin, as in the GSP route `validate`.
// 0x20801115 has flags 0x68 (NON_PRIVILEGED) and access right 2.
#[test]
fn native_control_refuses_access_right_controls_to_users() {
    let mut server = Server::<4, 64>::new();
    let mut objects = Reached(0);
    let root = subdevice_tree(&mut server, &mut objects, &CALLER);
    assert_eq!(
        subdevice_control(&mut server, &mut objects, &CALLER, root, 0x2080_1115, 8),
        status::INSUFFICIENT_PERMISSIONS
    );
    assert_eq!(objects.0, 0);
    let admin = Caller {
        admin: true,
        ..CALLER
    };
    assert_eq!(
        subdevice_control(&mut server, &mut objects, &admin, root, 0x2080_1115, 8),
        status::OK
    );
    assert_eq!(objects.0, 1);
}

// SET_INTERLEAVE_LEVEL (access right 2) is gated by the kernel adapter (`on_interleave_request`), not here.
#[test]
fn native_control_leaves_interleave_level_to_the_kernel_gate() {
    let mut server = Server::<4, 64>::new();
    let mut objects = Reached(0);
    let root = subdevice_tree(&mut server, &mut objects, &CALLER);
    let size = resources::parameter_size(0xa06c, true).unwrap() as usize;
    let mut params = std::vec![0u8; size];
    let (st, _) = alloc_as(
        &mut server,
        &mut objects,
        &CALLER,
        (root, 0x100, 0x200, 0xa06c),
        &mut params,
    );
    assert_eq!(st, status::OK);
    let control = Control {
        client: root,
        object: 0x200,
        cmd: 0xa06c_0107,
        flags: 0,
        params_size: 4,
        pointer_nonnull: true,
    };
    let st = server.control(
        &CALLER,
        &control,
        &mut [2, 0, 0, 0],
        &EMPTY,
        &mut objects,
        &mut UserWrites::default(),
    );
    assert_eq!(st, status::OK);
    assert_eq!(objects.0, 1);
}

// `ksmdbgssnConstruct_IMPL` (CPU-RM): the debugged client and its 3D object must exist and the
// caller needs debug rights on the object. A user may not attach a debugger to another user's object.
#[test]
fn debugger_alloc_refuses_a_foreign_app_client() {
    let mut server = Server::<4, 64>::new();
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let victim_caller = Caller { owner: 8, ..CALLER };
    let victim = subdevice_tree(&mut server, &mut objects, &victim_caller);
    let attacker = subdevice_tree(&mut server, &mut objects, &CALLER);
    let mut params = [0u8; 12];
    params[4..8].copy_from_slice(&victim.to_le_bytes());
    params[8..12].copy_from_slice(&0x101u32.to_le_bytes());
    let (st, _) = alloc_as(
        &mut server,
        &mut objects,
        &CALLER,
        (attacker, 0x100, 0x200, 0x83de),
        &mut params,
    );
    assert_eq!(st, status::INSUFFICIENT_PERMISSIONS);
    assert!(server.object(attacker, 0x200).is_none());
    // A target object that does not exist under the app client.
    params[4..8].copy_from_slice(&attacker.to_le_bytes());
    params[8..12].copy_from_slice(&0x999u32.to_le_bytes());
    let (st, _) = alloc_as(
        &mut server,
        &mut objects,
        &CALLER,
        (attacker, 0x100, 0x201, 0x83de),
        &mut params,
    );
    assert_eq!(st, status::INVALID_OBJECT_PARENT);
}

#[test]
fn debugger_alloc_returns_invalid_client_for_a_missing_app_client() {
    let mut server = Server::<4, 64>::new();
    let mut objects = Reached(0);
    let root = subdevice_tree(&mut server, &mut objects, &CALLER);
    let mut params = [0u8; 12];
    params[4..8].copy_from_slice(&(root + 1).to_le_bytes());
    params[8..12].copy_from_slice(&0x101u32.to_le_bytes());
    let (st, _) = alloc_as(
        &mut server,
        &mut objects,
        &CALLER,
        (root, 0x100, 0x200, 0x83de),
        &mut params,
    );
    assert_eq!(st, status::INVALID_CLIENT);
}

#[test]
fn debugger_alloc_keeps_own_client_not_admin() {
    let mut server = Server::<4, 64>::new();
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let victim_caller = Caller { owner: 8, ..CALLER };
    let victim = subdevice_tree(&mut server, &mut objects, &victim_caller);
    let own = subdevice_tree(&mut server, &mut objects, &CALLER);
    // hAppClient 0 names the caller's own client.
    let mut params = [0u8; 12];
    params[8..12].copy_from_slice(&0x101u32.to_le_bytes());
    let (st, _) = alloc_as(
        &mut server,
        &mut objects,
        &CALLER,
        (own, 0x100, 0x200, 0x83de),
        &mut params,
    );
    assert_eq!(st, status::OK);
    params[4..8].copy_from_slice(&victim.to_le_bytes());
    let admin = Caller {
        admin: true,
        ..CALLER
    };
    // RS_ACCESS_DEBUG has no RS_ACCESS_FLAG_ALLOW_PRIVILEGED (rs_access_rights.c): an administrator needs a share too
    let (st, _) = alloc_as(
        &mut server,
        &mut objects,
        &admin,
        (own, 0x100, 0x201, 0x83de),
        &mut params,
    );
    assert_eq!(st, status::INSUFFICIENT_PERMISSIONS);
}

/// A debugger session (0x83de) under client `attacker`'s device 0x100, named `handle`, on the victim's 0x101: the
/// status of its alloc (`ksmdbgssnConstruct_IMPL` checks RS_ACCESS_DEBUG on the victim's object).
fn debugger(
    server: &mut Server<4, 64>,
    objects: &mut AnyClass,
    attacker: u32,
    handle: u32,
    victim: u32,
) -> NvStatus {
    let mut params = [0u8; 12];
    params[4..8].copy_from_slice(&victim.to_le_bytes());
    params[8..12].copy_from_slice(&0x101u32.to_le_bytes());
    alloc_as(
        server,
        objects,
        &CALLER,
        (attacker, 0x100, handle, 0x83de),
        &mut params,
    )
    .0
}

// `ksmdbgssnConstruct_IMPL` checks RS_ACCESS_DEBUG: a share that grants only RS_ACCESS_DUP_OBJECT, direct
// (`NV_ESC_RM_SHARE`) or inherited (0xd04), admits no debugger; one that includes the debug right does.
#[test]
fn debugger_alloc_needs_the_debug_right_of_a_share() {
    let mut server = Server::<4, 64>::new();
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let victim_caller = Caller { owner: 8, ..CALLER };
    let victim = subdevice_tree(&mut server, &mut objects, &victim_caller);
    let attacker = subdevice_tree(&mut server, &mut objects, &CALLER);
    // direct CLIENT share with the dup right only, then the debug right composed onto it
    assert_eq!(
        server.share_resource(
            &victim_caller,
            victim,
            0x101,
            attacker,
            3,
            0,
            ACCESS_DUP_OBJECT
        ),
        status::OK
    );
    assert_eq!(
        debugger(&mut server, &mut objects, attacker, 0x200, victim),
        status::INSUFFICIENT_PERMISSIONS
    );
    assert_eq!(
        server.share_resource(&victim_caller, victim, 0x101, attacker, 3, 4, ACCESS_DEBUG),
        status::OK
    );
    assert_eq!(
        debugger(&mut server, &mut objects, attacker, 0x201, victim),
        status::OK
    );
    // revoking the debug right leaves the dup right
    assert_eq!(
        server.share_resource(&victim_caller, victim, 0x101, attacker, 3, 5, ACCESS_DEBUG),
        status::OK
    );
    assert_eq!(
        debugger(&mut server, &mut objects, attacker, 0x202, victim),
        status::INSUFFICIENT_PERMISSIONS
    );
    assert!(server.may_dup_from(&CALLER, attacker, victim, 0x101));
    // the inherited policy of the victim's client, dup right only, then with the debug right; it reaches an object
    // whose own list was never modified, so it is another victim's (`rsAccessGetActiveShareList`)
    let victim = subdevice_tree(&mut server, &mut objects, &victim_caller);
    let inherit = |server: &mut Server<4, 64>, objects: &mut AnyClass, mask: u32| {
        let mut p = [0u8; 12];
        p[0..4].copy_from_slice(&attacker.to_le_bytes());
        p[4..8].copy_from_slice(&mask.to_le_bytes());
        p[8..10].copy_from_slice(&3u16.to_le_bytes());
        p[10] = 0;
        server.control(
            &victim_caller,
            &Control {
                client: victim,
                object: victim,
                cmd: 0xd04,
                flags: 0,
                params_size: 12,
                pointer_nonnull: true,
            },
            &mut p,
            &EMPTY,
            objects,
            &mut UserWrites::default(),
        )
    };
    assert_eq!(
        inherit(&mut server, &mut objects, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert_eq!(
        debugger(&mut server, &mut objects, attacker, 0x203, victim),
        status::INSUFFICIENT_PERMISSIONS
    );
    assert_eq!(inherit(&mut server, &mut objects, ACCESS_DEBUG), status::OK);
    assert_eq!(
        debugger(&mut server, &mut objects, attacker, 0x204, victim),
        status::OK
    );
}

// A direct share keeps its access mask (`rsShareListInsert` / `rsShareListRemove`): a policy without the dup right
// admits no duplication, a compose grant adds rights to the policy, a revoke takes them away and a policy left
// with no right goes.
#[test]
fn a_direct_share_grants_only_the_rights_of_its_mask() {
    let mut server = Server::<4, 64>::new();
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let owner = Caller { owner: 8, ..CALLER };
    let root = subdevice_tree(&mut server, &mut objects, &owner);
    let dst = subdevice_tree(&mut server, &mut objects, &CALLER);
    let stranger = Caller {
        owner: 9,
        pid: 99,
        ..CALLER
    };
    // ALL with the debug right only: no duplication
    assert_eq!(
        server.share_resource(&owner, root, 0x101, 0, 1, 0, ACCESS_DEBUG),
        status::OK
    );
    assert!(!server.may_dup_from(&stranger, dst, root, 0x101));
    // a compose grant adds the dup right to the same ALL policy, a revoke of it takes it away again
    assert_eq!(
        server.share_resource(&owner, root, 0x101, 0, 1, 4, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, dst, root, 0x101));
    assert_eq!(
        server.share_resource(&owner, root, 0x101, 0, 1, 5, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(!server.may_dup_from(&stranger, dst, root, 0x101));
    // a CLIENT target with a zero mask grants nothing; composing the dup right onto it does
    assert_eq!(
        server.share_resource(&owner, root, 0x101, dst, 3, 0, 0),
        status::OK
    );
    assert!(!server.may_dup_from(&stranger, dst, root, 0x101));
    assert_eq!(
        server.share_resource(&owner, root, 0x101, dst, 3, 4, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, dst, root, 0x101));
    // revoking its only right removes the target
    assert_eq!(
        server.share_resource(&owner, root, 0x101, dst, 3, 5, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(!server.may_dup_from(&stranger, dst, root, 0x101));
}

// `rsAccessGetActiveShareList` takes the nearest modified list on the way up: the first change to an
// object's list hides the client's inherited list from it and its children; a compose starts from a copy of it.
#[test]
fn a_replaced_share_list_hides_the_inherited_one() {
    let mut server = Server::<4, 64>::new();
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let owner = Caller { owner: 8, ..CALLER };
    let root = subdevice_tree(&mut server, &mut objects, &owner);
    let dst = subdevice_tree(&mut server, &mut objects, &CALLER);
    let stranger = Caller {
        owner: 9,
        pid: 99,
        ..CALLER
    };
    let mut all = [0u8; 12];
    all[4..8].copy_from_slice(&ACCESS_DUP_OBJECT.to_le_bytes());
    all[8..10].copy_from_slice(&1u16.to_le_bytes());
    assert_eq!(
        server.control(
            &owner,
            &Control {
                client: root,
                object: root,
                cmd: 0xd04,
                flags: 0,
                params_size: 12,
                pointer_nonnull: true,
            },
            &mut all,
            &EMPTY,
            &mut objects,
            &mut UserWrites::default(),
        ),
        status::OK
    );
    let may =
        |server: &Server<4, 64>, object: u32| server.may_dup_from(&stranger, dst, root, object);
    assert!(may(&server, 0x100) && may(&server, 0x101));
    // a compose grant keeps what is inherited
    assert_eq!(
        server.share_resource(&owner, root, 0x101, 0, 4, 4, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(may(&server, 0x101));
    // a refused call changes nothing
    assert_eq!(
        server.share_resource(&owner, root, 0x101, 0, 99, 4, ACCESS_DUP_OBJECT),
        status::INVALID_ARGUMENT
    );
    assert!(may(&server, 0x101));
    // a compose revoke on the subdevice withdraws the inherited grant there only
    assert_eq!(
        server.share_resource(&owner, root, 0x101, 0, 1, 5, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(!may(&server, 0x101) && may(&server, 0x100));
    // a list replaced on the device holds for its children too
    let root = subdevice_tree(&mut server, &mut objects, &owner);
    assert_eq!(
        server.control(
            &owner,
            &Control {
                client: root,
                object: root,
                cmd: 0xd04,
                flags: 0,
                params_size: 12,
                pointer_nonnull: true,
            },
            &mut all,
            &EMPTY,
            &mut objects,
            &mut UserWrites::default(),
        ),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, dst, root, 0x101));
    assert_eq!(
        server.share_resource(&owner, root, 0x100, 0, 4, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(!server.may_dup_from(&stranger, dst, root, 0x100));
    assert!(!server.may_dup_from(&stranger, dst, root, 0x101));
}

/// An owner tree plus two destination clients B and C, and a caller of another owner and process.
fn share_fixture() -> (Server<4, 64>, AnyClass, Caller, u32, u32, u32, Caller) {
    let mut server = Server::<4, 64>::new();
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let owner = Caller { owner: 8, ..CALLER };
    let root = subdevice_tree(&mut server, &mut objects, &owner);
    let b = subdevice_tree(&mut server, &mut objects, &CALLER);
    let c = subdevice_tree(&mut server, &mut objects, &CALLER);
    let stranger = Caller {
        owner: 9,
        pid: 99,
        ..CALLER
    };
    (server, objects, owner, root, b, c, stranger)
}

// A compose on an object starts from a copy of the active list (`clientShareResource_IMPL`), so an inherited REQUIRE
// also withholds the rights the object composes on top.
#[test]
fn a_composed_grant_keeps_an_inherited_require() {
    let (mut server, _objects, owner, root, b, c, stranger) = share_fixture();
    // on the client handle: ALL may dup, as long as the destination is B
    assert_eq!(
        server.share_resource(&owner, root, root, 0, 1, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert_eq!(
        server.share_resource(&owner, root, root, b, 3, 6, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, b, root, 0x101));
    assert!(!server.may_dup_from(&stranger, c, root, 0x101));
    // an ALL grant composed onto the subdevice does not admit C
    assert_eq!(
        server.share_resource(&owner, root, 0x101, 0, 1, 4, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, b, root, 0x101));
    assert!(!server.may_dup_from(&stranger, c, root, 0x101));
}

// An object without a list of its own uses the nearest modified list on the way up (`rsAccessGetActiveShareList`),
// a CLIENT grant included.
#[test]
fn an_unmodified_child_uses_the_list_of_its_parent() {
    let (mut server, _objects, owner, root, b, c, stranger) = share_fixture();
    assert_eq!(
        server.share_resource(&owner, root, 0x100, b, 3, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, b, root, 0x100));
    assert!(server.may_dup_from(&stranger, b, root, 0x101));
    assert!(!server.may_dup_from(&stranger, c, root, 0x100));
    assert!(!server.may_dup_from(&stranger, c, root, 0x101));
}

// The first compose revoke on an object copies the active list and then takes only the revoked rights away
// (`rsShareListRemove`), so the inherited rights it does not name stay.
#[test]
fn a_compose_revoke_keeps_the_inherited_rights_it_does_not_name() {
    let (mut server, mut objects, owner, root, b, _c, stranger) = share_fixture();
    assert_eq!(
        server.share_resource(
            &owner,
            root,
            root,
            0,
            1,
            0,
            ACCESS_DUP_OBJECT | ACCESS_DEBUG
        ),
        status::OK
    );
    // the inherited debug right admits a debugger before the revoke, not after it; the dup right stays
    assert_eq!(
        debugger(&mut server, &mut objects, b, 0x1ff, root),
        status::OK
    );
    assert_eq!(
        server.share_resource(&owner, root, 0x101, 0, 1, 5, ACCESS_DEBUG),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, b, root, 0x101));
    assert_eq!(
        debugger(&mut server, &mut objects, b, 0x200, root),
        status::INSUFFICIENT_PERMISSIONS
    );
    // revoking the dup right too leaves no right: the subdevice is no longer shared, the device still is
    assert_eq!(
        server.share_resource(&owner, root, 0x101, 0, 1, 5, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(!server.may_dup_from(&stranger, b, root, 0x101));
    assert!(server.may_dup_from(&stranger, b, root, 0x100));
}

// A REQUIRE policy of the source client's inherited list withholds its rights from that list's grants when the
// caller does not meet it (`_rsAccessGetSharedRights`, rs_access_map.c): an inherited allow is not enough alone.
#[test]
fn an_inherited_require_withholds_the_rights_of_the_inherited_grants() {
    let mut server = Server::<4, 64>::new();
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let owner = Caller { owner: 8, ..CALLER };
    let root = subdevice_tree(&mut server, &mut objects, &owner);
    let allowed = subdevice_tree(&mut server, &mut objects, &CALLER);
    let other = subdevice_tree(&mut server, &mut objects, &CALLER);
    let stranger = Caller {
        owner: 9,
        pid: 99,
        ..CALLER
    };
    let inherit =
        |server: &mut Server<4, 64>, objects: &mut AnyClass, target: u32, kind: u16, action: u8| {
            let mut p = [0u8; 12];
            p[0..4].copy_from_slice(&target.to_le_bytes());
            p[4..8].copy_from_slice(&ACCESS_DUP_OBJECT.to_le_bytes());
            p[8..10].copy_from_slice(&kind.to_le_bytes());
            p[10] = action;
            server.control(
                &owner,
                &Control {
                    client: root,
                    object: root,
                    cmd: 0xd04,
                    flags: 0,
                    params_size: 12,
                    pointer_nonnull: true,
                },
                &mut p,
                &EMPTY,
                objects,
                &mut UserWrites::default(),
            )
        };
    // an inherited ALL allow lets a stranger dup into any client
    assert_eq!(inherit(&mut server, &mut objects, 0, 1, 0), status::OK);
    assert!(server.may_dup_from(&stranger, allowed, root, 0x101));
    assert!(server.may_dup_from(&stranger, other, root, 0x101));
    // a RS_SHARE_TYPE_GPU REQUIRE on a GpuResource (the subdevice) is met only by a dup under its device
    // (gpu_resource.c:285-321), and `may_dup_from` names no destination parent
    assert_eq!(inherit(&mut server, &mut objects, 0, 6, 6), status::OK);
    assert!(!server.may_dup_from(&stranger, allowed, root, 0x101));
    assert!(server.may_dup_from_device(&stranger, allowed, root, 0x101, true));
    // the owner's own right does not come from the list
    assert!(server.may_dup_from(&owner, other, root, 0x101));
    // a plain allow starts the list over; a composed REQUIRE naming one client keeps the dup right from every other
    assert_eq!(inherit(&mut server, &mut objects, 0, 1, 0), status::OK);
    assert_eq!(
        inherit(&mut server, &mut objects, allowed, 3, 6),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, allowed, root, 0x101));
    assert!(!server.may_dup_from(&stranger, other, root, 0x101));
    // the named client going away removes its grants, not the requirement (`clientFreeAccessBackRefs_IMPL`), and a
    // client that takes the handle afterwards does not meet it
    assert!(server.free_client_by_handle(allowed, &mut objects));
    assert!(!server.may_dup_from(&stranger, other, root, 0x101));
    let mut again = Alloc {
        root: allowed,
        parent: 0,
        new: 0,
        class: 0x41,
        flags: 0,
    };
    assert_eq!(
        server.alloc(&stranger, &mut again, false, &mut [], &mut objects),
        status::OK
    );
    assert!(!server.may_dup_from(&stranger, allowed, root, 0x101));
    // a revoke naming the freed client's handle still lifts the requirement
    assert_eq!(
        inherit(&mut server, &mut objects, allowed, 3, 7),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, other, root, 0x101));
}

#[test]
fn gss_legacy_controls_are_not_sized_by_an_exported_row_under_615() {
    use crate::rmapi::abi::{self, Abi};
    let mut server: Server<4, 64> = Server::new();
    let mut request = Alloc {
        root: 0,
        parent: 0,
        new: 0,
        class: 0x41,
        flags: 0,
    };
    assert_eq!(
        server.alloc(&CALLER, &mut request, false, &mut [], &mut NoObjects),
        status::OK
    );
    let control = |cmd: u32, params_size: u32| Control {
        client: request.new,
        object: request.new,
        cmd,
        flags: 0,
        params_size,
        pointer_nonnull: params_size != 0,
    };
    // 0x208081f4 is exported by a 615 class with 2052 bytes; the 615 RM forwards it to GSP-RM before any lookup
    let row = abi::tables(Abi::Gmc)
        .methods
        .iter()
        .find(|m| m.id == 0x2080_81f4)
        .map(|m| m.param_size);
    assert_eq!(row, Some(2052));
    abi::set_thread_override(Some(Abi::Gmc));
    let gss = server.control_plan(&CALLER, &control(0x2080_81f4, 7));
    // an ordinary 615 control keeps its fixed size
    let ordinary = server.control_plan(&CALLER, &control(0x2080_0102, 7));
    abi::set_thread_override(None);
    assert_eq!(gss, ControlPlan::Copy(7));
    assert_eq!(ordinary, ControlPlan::Done(status::INVALID_ARGUMENT));
}

#[test]
fn global_control_index_preserves_first_match_and_misses() {
    use super::control_lookup::first_by_id;
    use super::control_table::METHODS;
    for method in &METHODS {
        let expected = METHODS.iter().find(|entry| entry.id == method.id);
        assert!(core::ptr::eq(
            first_by_id(method.id).unwrap(),
            expected.unwrap()
        ));
        for neighbor in [method.id.wrapping_sub(1), method.id.wrapping_add(1)] {
            assert_eq!(
                first_by_id(neighbor),
                METHODS.iter().find(|entry| entry.id == neighbor)
            );
        }
    }
    for command in [0, 1, u32::MAX] {
        assert_eq!(
            first_by_id(command),
            METHODS.iter().find(|entry| entry.id == command)
        );
    }
}

std::thread_local! {
    /// The most entries a [`LimitedVec`] of this test thread may grow to: lowering it makes allocation fail from then
    /// on, while room already reserved stays.
    static VEC_LIMIT: core::cell::Cell<usize> = const { core::cell::Cell::new(usize::MAX) };
}

/// Vector storage that keeps the capacity it reserved and grows no further than [`VEC_LIMIT`]: room is the backing
/// vector's real capacity, so a push within it never allocates, and one past it allocates only in
/// [`Self::grow_to`].
struct LimitedVec<T> {
    items: Vec<T>,
}
impl<T> LimitedVec<T> {
    fn grow_to(&mut self, min: usize) -> bool {
        if min <= self.items.capacity() {
            return true;
        }
        if min > VEC_LIMIT.with(|limit| limit.get()) {
            return false;
        }
        // `try_reserve_exact` takes the amount beyond the current length
        self.items.try_reserve_exact(min - self.items.len()).is_ok()
    }
}
impl<T> super::slab::VecStorage<T> for LimitedVec<T> {
    const EMPTY: Self = Self { items: Vec::new() };
    fn as_slice(&self) -> &[T] {
        self.items.as_slice()
    }
    fn as_mut_slice(&mut self) -> &mut [T] {
        self.items.as_mut_slice()
    }
    fn clear(&mut self) {
        self.items.clear();
    }
    fn try_push(&mut self, value: T) -> bool {
        if !self.grow_to(self.items.len() + 1) {
            return false;
        }
        self.items.push(value);
        true
    }
    fn pop(&mut self) -> Option<T> {
        self.items.pop()
    }
    fn reserve_total(&mut self, min_cap: usize) -> bool {
        self.grow_to(min_cap)
    }
}
struct LimitedAlloc;
impl super::slab::RmAlloc for LimitedAlloc {
    type Slots<T> = Vec<Option<T>>;
    type Vec<T> = LimitedVec<T>;
}

/// The deepest chain of `any_parent` objects the server admits (`MAX_RESOURCE_DEPTH`, #2083; a chain deeper than the
/// free-order walk can no longer be built) is freed with its client children first, and nothing stays behind.
#[test]
fn a_client_free_destroys_the_deepest_chain_children_first() {
    type ChainServer = Server<4, 64, LimitedAlloc>;
    VEC_LIMIT.with(|limit| limit.set(usize::MAX));
    let mut server = std::boxed::Box::new(ChainServer::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let mut alloc = |server: &mut ChainServer, root: u32, parent: u32, new: u32, class: u32| {
        // the client (0x41) is allocated without parameters, as `alloc_root` above does
        let nonnull = class != 0x41;
        let size = resources::parameter_size(class, nonnull).unwrap() as usize;
        let mut params = std::vec![0u8; size];
        let mut request = Alloc {
            root,
            parent,
            new,
            class,
            flags: 0,
        };
        let st = server.alloc(&CALLER, &mut request, nonnull, &mut params, &mut objects);
        (st, request.new)
    };
    let (st, root) = alloc(&mut server, 0, 0, 0, 0x41);
    assert_eq!(st, status::OK);
    assert_eq!(alloc(&mut server, root, root, 0x100, 0x80).0, status::OK);
    // 0x2 (context DMA) takes any parent, so it can nest in itself: 0x100 is at depth 1, the chain below it fills
    // the depths up to MAX_RESOURCE_DEPTH, and one more level is refused
    let chain = u32::from(MAX_RESOURCE_DEPTH) - 1;
    let mut parent = 0x100;
    for handle in 0x200u32..0x200 + chain {
        assert_eq!(
            alloc(&mut server, root, parent, handle, 0x2).0,
            status::OK,
            "{handle:#x}"
        );
        parent = handle;
    }
    assert_eq!(
        alloc(&mut server, root, parent, 0x200 + chain, 0x2).0,
        status::INVALID_OBJECT_PARENT
    );
    objects.destroyed.clear();
    let freed = server.free(&CALLER, root, root, &mut objects);
    assert_eq!((freed.status, freed.client), (status::OK, true));
    assert_eq!((server.client_count(), server.resource_count()), (0, 0));
    let at = |handle: u32| objects.destroyed.iter().position(|h| *h == handle).unwrap();
    for handle in 0x200u32 + 1..0x200 + chain {
        assert!(at(handle) < at(handle - 1), "{handle:#x} after its parent");
    }
    assert!(at(0x200) < at(0x100));
}

/// A resource is inserted only with room for it in the pending-free list, so every later free (a subtree below the
/// client, then the client) frees all of its resources, children first, even once nothing can be allocated any more;
/// a resource the list has no room for is refused, and the client's handle and resource handles can be reused after.
#[test]
fn frees_need_no_allocation_and_leave_nothing_behind() {
    type LimitedServer = Server<4, 64, LimitedAlloc>;
    let mut server = std::boxed::Box::new(LimitedServer::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let alloc_root = |server: &mut LimitedServer, objects: &mut AnyClass, handle: u32| {
        let mut request = Alloc {
            root: handle,
            parent: 0,
            new: 0,
            class: 0x41,
            flags: 0,
        };
        let st = server.alloc(&CALLER, &mut request, false, &mut [], objects);
        (st, request.new)
    };
    let alloc_child = |server: &mut LimitedServer,
                       objects: &mut AnyClass,
                       root: u32,
                       (handle, class, parent): (u32, u32, u32)| {
        let size = resources::parameter_size(class, true).unwrap() as usize;
        let mut params = std::vec![0u8; size];
        let mut request = Alloc {
            root,
            parent: if parent == 0 { root } else { parent },
            new: handle,
            class,
            flags: 0,
        };
        server.alloc(&CALLER, &mut request, true, &mut params, objects)
    };
    let tree = [
        (0x100u32, 0x80u32, 0u32),
        (0x101, 0x2080, 0x100),
        (0x120, 0x40, 0x100),
    ];
    let channel = (0x121u32, 0x3eu32, 0x100u32);
    let group = (0x130u32, 0xa06cu32, 0x100u32);

    // Without room in the pending-free list a resource is refused and leaves nothing.
    VEC_LIMIT.with(|limit| limit.set(0));
    let (st, root) = alloc_root(&mut server, &mut objects, 0);
    assert_eq!(st, status::OK);
    assert_eq!(
        alloc_child(&mut server, &mut objects, root, tree[0]),
        status::INSUFFICIENT_RESOURCES
    );
    assert!(server.object(root, tree[0].0).is_none());
    assert_eq!(server.resource_count(), 0);

    VEC_LIMIT.with(|limit| limit.set(usize::MAX));
    for entry in tree.into_iter().chain([channel, group]) {
        assert_eq!(
            alloc_child(&mut server, &mut objects, root, entry),
            status::OK,
            "{:#x}",
            entry.0
        );
    }
    assert_eq!(server.resource_count(), tree.len() + 2);

    // Nothing can be allocated now; the GSP-RM pre-free selection is still complete, and a free of the device (not
    // the client) still frees its whole subtree.
    VEC_LIMIT.with(|limit| limit.set(0));
    assert_eq!(
        server.high_priority_free_roots(Some(CALLER.owner), root, 0x100, &objects),
        [group.0]
    );
    let freed = server.free(&CALLER, root, 0x100, &mut objects);
    assert_eq!((freed.status, freed.client), (status::OK, false));
    assert_eq!(server.resource_count(), 0);
    let at = |objects: &AnyClass, handle: u32| {
        objects.destroyed.iter().position(|h| *h == handle).unwrap()
    };
    assert!(at(&objects, 0x101) < at(&objects, 0x100) && at(&objects, 0x120) < at(&objects, 0x100));

    // The same with the client: rebuilt, then freed with nothing to allocate.
    VEC_LIMIT.with(|limit| limit.set(usize::MAX));
    for entry in tree {
        assert_eq!(
            alloc_child(&mut server, &mut objects, root, entry),
            status::OK,
            "{:#x}",
            entry.0
        );
    }
    VEC_LIMIT.with(|limit| limit.set(0));
    objects.destroyed.clear();
    let freed = server.free(&CALLER, root, root, &mut objects);
    assert_eq!((freed.status, freed.client), (status::OK, true));
    assert_eq!((server.client_count(), server.resource_count()), (0, 0));
    assert!(at(&objects, 0x101) < at(&objects, 0x100) && at(&objects, 0x120) < at(&objects, 0x100));

    // The client handle again: nothing of the old client is visible, and its handles are free.
    VEC_LIMIT.with(|limit| limit.set(usize::MAX));
    let (st, again) = alloc_root(&mut server, &mut objects, root);
    assert_eq!((st, again), (status::OK, root));
    for (handle, ..) in tree {
        assert!(server.object(root, handle).is_none(), "{handle:#x}");
    }
    for entry in tree.into_iter().chain([channel]) {
        assert_eq!(
            alloc_child(&mut server, &mut objects, root, entry),
            status::OK,
            "{:#x}",
            entry.0
        );
    }
}

/// A constructor that asks for internal children (`Scope::internal`) on its object.
struct WithChildren {
    children: usize,
    granted: Vec<u32>,
}
impl Objects for WithChildren {
    fn construct(
        &mut self,
        object: &ObjectRef,
        _: &'static ResourceDescriptor,
        _: &mut [u8],
        scope: &Scope,
    ) -> NvStatus {
        self.granted.clear();
        if object.class != 0x80 {
            return status::OK;
        }
        for _ in 0..self.children {
            let Some(handle) = (scope.internal)(object.handle, 0x2080) else {
                return status::INSUFFICIENT_RESOURCES;
            };
            self.granted.push(handle);
        }
        status::OK
    }
    fn destruct(&mut self, _: &ObjectRef) {}
    fn control(&mut self, _: &Caller, _: &ObjectRef, _: &ControlMethod, _: &mut [u8]) -> NvStatus {
        status::NOT_SUPPORTED
    }
}

/// Every internal child a constructor is granted is in the table once the allocation succeeds: room for it (a table
/// slot and its pending-free-list entry) is held before the constructor runs, and without that room the constructor is
/// refused the child, so the allocation fails and leaves nothing. Checked for every growth limit of the list, past the
/// entries it holds for the walk besides one for each table slot.
#[test]
fn granted_internal_children_are_always_inserted() {
    type LimitedServer = Server<4, 64, LimitedAlloc>;
    let (mut succeeded, mut refused) = (0, 0);
    for room in 0..64 {
        let mut server = std::boxed::Box::new(LimitedServer::new());
        let mut objects = WithChildren {
            children: 3,
            granted: Vec::new(),
        };
        VEC_LIMIT.with(|limit| limit.set(usize::MAX));
        let mut request = Alloc {
            root: 0,
            parent: 0,
            new: 0,
            class: 0x41,
            flags: 0,
        };
        assert_eq!(
            server.alloc(&CALLER, &mut request, false, &mut [], &mut objects),
            status::OK
        );
        let root = request.new;

        VEC_LIMIT.with(|limit| limit.set(room));
        let size = resources::parameter_size(0x80, true).unwrap() as usize;
        let mut params = std::vec![0u8; size];
        let mut request = Alloc {
            root,
            parent: root,
            new: 0x100,
            class: 0x80,
            flags: 0,
        };
        let st = server.alloc(&CALLER, &mut request, true, &mut params, &mut objects);
        if st == status::OK {
            succeeded += 1;
            assert_eq!(objects.granted.len(), 3, "room {room}");
            for handle in &objects.granted {
                let child = server.object(root, *handle);
                assert!(
                    child.is_some_and(|child| child.parent == 0x100),
                    "room {room}: {handle:#x}"
                );
            }
            assert_eq!(server.resource_count(), 4, "room {room}");
        } else {
            refused += 1;
            assert_eq!(st, status::INSUFFICIENT_RESOURCES, "room {room}");
            assert!(objects.granted.is_empty(), "room {room}");
            assert_eq!(server.resource_count(), 0, "room {room}");
        }
    }
    VEC_LIMIT.with(|limit| limit.set(usize::MAX));
    assert!(succeeded > 0 && refused > 0, "{succeeded} {refused}");
}

/// Allocates a device whose constructor asks for three internal children in a table of `R` resource slots; returns the
/// status and how many children the constructor was granted.
fn device_with_children_in<const R: usize>() -> (NvStatus, usize) {
    let mut server = std::boxed::Box::new(Server::<4, R>::new());
    let mut objects = WithChildren {
        children: 3,
        granted: Vec::new(),
    };
    let mut request = Alloc {
        root: 0,
        parent: 0,
        new: 0,
        class: 0x41,
        flags: 0,
    };
    assert_eq!(
        server.alloc(&CALLER, &mut request, false, &mut [], &mut objects),
        status::OK
    );
    let root = request.new;
    let size = resources::parameter_size(0x80, true).unwrap() as usize;
    let mut params = std::vec![0u8; size];
    let mut request = Alloc {
        root,
        parent: root,
        new: 0x100,
        class: 0x80,
        flags: 0,
    };
    let st = server.alloc(&CALLER, &mut request, true, &mut params, &mut objects);
    (st, objects.granted.len())
}

/// Internal children are granted all or nothing: a table with room for some but not all that one constructor may ask
/// for refuses the first request, so a constructor never holds an earlier grant when a later one is refused (it would
/// have changed existing objects on the strength of it).
#[test]
fn internal_children_are_granted_all_or_nothing() {
    // The device's slot plus two or three empty ones: room for the three asked for, not for INTERNAL_PER_REQUEST.
    assert_eq!(
        device_with_children_in::<3>(),
        (status::INSUFFICIENT_RESOURCES, 0)
    );
    assert_eq!(
        device_with_children_in::<4>(),
        (status::INSUFFICIENT_RESOURCES, 0)
    );
    assert_eq!(
        device_with_children_in::<{ INTERNAL_PER_REQUEST }>(),
        (status::INSUFFICIENT_RESOURCES, 0)
    );
    // The device's slot and INTERNAL_PER_REQUEST empty ones: every child is granted.
    assert_eq!(
        device_with_children_in::<{ INTERNAL_PER_REQUEST + 1 }>(),
        (status::OK, 3)
    );
    assert_eq!(device_with_children_in::<64>(), (status::OK, 3));
}

const FLAG_PRIVILEGED: u32 = 0x4;
const FLAG_NON_PRIVILEGED: u32 = 0x8;

/// The 580.178.04 commands a 615-or-later client may send without being an administrator, read from the
/// tables: PRIVILEGED in 580.178.04, and NON_PRIVILEGED with the same parameter block in every compiled-in
/// GMCAPI-generation profile.
fn privileged_in_580_only() -> Vec<u32> {
    use crate::rmapi::control_table::METHODS;
    let mut found: Vec<u32> = METHODS
        .iter()
        .filter(|old| old.flags & FLAG_PRIVILEGED != 0)
        .filter(|old| {
            crate::profile::PROFILES.iter().all(|profile| {
                profile.tables.methods.iter().any(|new| {
                    new.id == old.id
                        && new.class == old.class
                        && new.param_size == old.param_size
                        && new.flags & FLAG_NON_PRIVILEGED != 0
                        && new.flags & FLAG_PRIVILEGED == 0
                })
            })
        })
        .map(|old| old.id)
        .collect();
    found.sort_unstable();
    found.dedup();
    found
}

#[test]
fn r615_unprivileged_controls_are_the_ones_the_release_tables_relax() {
    // NV2080_CTRL_CMD_CE_GET_LCE_SHIM_INFO: 0x145 in 580.178.04, 0x149 from 615.71.09 on, 12 bytes in both.
    let relaxed = privileged_in_580_only();
    assert_eq!(relaxed, [0x2080_2a0c]);
    for &cmd in &relaxed {
        assert!(r615_unprivileged_control(cmd));
    }
    // A command the 615 generation relaxed with a different parameter block is not one of them
    // (0x2080_1361: 16 bytes PRIVILEGED in 580.178.04, 8,208 bytes NON_PRIVILEGED from 615.71.09 on).
    assert!(!r615_unprivileged_control(0x2080_1361));
    assert!(!r615_unprivileged_control(0x2080_1362));
}

#[test]
fn lce_shim_info_needs_no_administrator_under_the_580_interface_only() {
    use crate::rmapi::abi::{set_thread_override, Abi};
    const LCE_SHIM_INFO: u32 = 0x2080_2a0c;
    // Still PRIVILEGED in 580.178.04's table: NV2080_CTRL_CMD_CE_UPDATE_PCE_LCE_MAPPINGS_V2 (the next entry).
    const STILL_PRIVILEGED: u32 = 0x2080_2a0d;

    set_thread_override(Some(Abi::R580));
    let method = control_info(LCE_SHIM_INFO).unwrap();
    assert_ne!(method.flags & FLAG_PRIVILEGED, 0);
    assert!(unprivileged_since_r615(LCE_SHIM_INFO));
    assert_ne!(
        control_info(STILL_PRIVILEGED).unwrap().flags & FLAG_PRIVILEGED,
        0
    );
    assert!(!unprivileged_since_r615(STILL_PRIVILEGED));

    // Under a GMCAPI-generation interface the active table is the release's own: nothing is added.
    set_thread_override(Some(Abi::Gmc));
    assert!(!unprivileged_since_r615(LCE_SHIM_INFO));
    set_thread_override(None);
}

#[test]
fn resource_nesting_bound_rejects_excess_depth_and_preserves_descendant_first_destruction() {
    let mut server: Server<4, 32> = Server::new();
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let client = client(&mut server, &mut objects);

    // Nest `NV01_EVENT` (`0x05`, `any_parent: true`, 24-byte required params) down to
    // `MAX_RESOURCE_DEPTH` (depth 1..=8).
    let mut handles = Vec::new();
    let mut parent = client;
    let mut params = [0u8; 24];
    for depth in 1..=MAX_RESOURCE_DEPTH {
        let mut req = Alloc {
            root: client,
            parent,
            new: 0x5000 + u32::from(depth),
            class: 0x05,
            flags: 0,
        };
        assert_eq!(
            server.alloc(&CALLER, &mut req, true, &mut params, &mut objects),
            status::OK,
            "depth {depth} must be allowed"
        );
        handles.push(req.new);
        parent = req.new;
    }

    // Attempting depth MAX_RESOURCE_DEPTH + 1 must fail with INVALID_OBJECT_PARENT on every
    // insertion path (`alloc`, `dup_resource`, `import_resource`, `alloc_internal_resource`,
    // `insert_gsp_mirror`).
    let mut too_deep = Alloc {
        root: client,
        parent,
        new: 0x5100,
        class: 0x05,
        flags: 0,
    };
    assert_eq!(
        server.alloc(&CALLER, &mut too_deep, true, &mut params, &mut objects),
        status::INVALID_OBJECT_PARENT
    );
    let mut dup_h = 0x5101;
    assert_eq!(
        server.dup_resource(&CALLER, client, parent, &mut dup_h, client, handles[0]),
        Err(status::INVALID_OBJECT_PARENT)
    );
    let mut imp_h = 0x5102;
    assert_eq!(
        server.import_resource(&CALLER, client, parent, &mut imp_h, 0x05, 0xa4ecfc, false),
        Err(status::INVALID_OBJECT_PARENT)
    );
    let mut int_h = 0x5103;
    assert_eq!(
        server.alloc_internal_resource(client, parent, &mut int_h, 0x05),
        Err(status::INVALID_OBJECT_PARENT)
    );
    assert_eq!(
        server.insert_gsp_mirror(&CALLER, client, parent, 0x5104, 0x05),
        status::INVALID_OBJECT_PARENT
    );

    // Freeing the client must destroy every descendant strictly before its ancestor, then client,
    // leaving no resources behind.
    let freed = server.free(&CALLER, client, client, &mut objects);
    assert_eq!(freed.status, status::OK);
    assert!(freed.client);
    let mut expected: Vec<u32> = handles.iter().copied().rev().collect();
    expected.push(client);
    assert_eq!(objects.destroyed, expected);
    assert!(
        handles.iter().all(|&h| server.object(client, h).is_none()),
        "all nested handles must be removed on client free"
    );

    // Static invariant: every non-`any_parent` class hierarchy across all compiled-in tables
    // (including any component not reachable from a root descriptor) is acyclic and stays within
    // MAX_RESOURCE_DEPTH < MAX_WALK_DEPTH.
    fn check_table_depth_bounded(table: &[ResourceDescriptor]) -> Result<u8, u32> {
        let mut children: std::collections::BTreeMap<u32, Vec<u32>> =
            std::collections::BTreeMap::new();
        let mut all_nodes: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
        for d in table {
            if d.any_parent {
                continue;
            }
            all_nodes.insert(d.internal_class);
            for &p in d.parents {
                all_nodes.insert(p);
                children.entry(p).or_default().push(d.internal_class);
            }
        }
        fn max_depth(
            node: u32,
            children: &std::collections::BTreeMap<u32, Vec<u32>>,
            visiting: &mut Vec<u32>,
            memo: &mut std::collections::BTreeMap<u32, u8>,
        ) -> Result<u8, u32> {
            if visiting.contains(&node) {
                return Err(node);
            }
            if let Some(&cached) = memo.get(&node) {
                return Ok(cached);
            }
            visiting.push(node);
            let mut best = 0u8;
            if let Some(nexts) = children.get(&node) {
                for &ch in nexts {
                    let sub = 1u8.saturating_add(max_depth(ch, children, visiting, memo)?);
                    if sub > best {
                        best = sub;
                    }
                }
            }
            visiting.pop();
            memo.insert(node, best);
            Ok(best)
        }
        let mut visiting = Vec::new();
        let mut memo = std::collections::BTreeMap::new();
        let mut worst = 0u8;
        for &node in &all_nodes {
            let d = max_depth(node, &children, &mut visiting, &mut memo)?;
            if d > worst {
                worst = d;
            }
        }
        Ok(worst)
    }

    // Negative control: a cycle disconnected from all root descriptors must be caught.
    const DISCONNECTED_CYCLE: [ResourceDescriptor; 2] = [
        ResourceDescriptor {
            class: 0xffe0,
            internal_class: 0xffe0,
            parameter_size: 0,
            required: false,
            multi_instance: true,
            any_parent: false,
            flags: 0,
            free_priority: 0,
            required_rights_count: 0,
            parents: &[0xffe1],
            class_info_symbol: "cycle_a",
        },
        ResourceDescriptor {
            class: 0xffe1,
            internal_class: 0xffe1,
            parameter_size: 0,
            required: false,
            multi_instance: true,
            any_parent: false,
            flags: 0,
            free_priority: 0,
            required_rights_count: 0,
            parents: &[0xffe0],
            class_info_symbol: "cycle_b",
        },
    ];
    assert!(
        check_table_depth_bounded(&DISCONNECTED_CYCLE).is_err(),
        "disconnected cycle must be rejected"
    );

    let main_depth = check_table_depth_bounded(&resources::RESOURCES)
        .expect("580 resource table must be acyclic");
    assert!(
        main_depth <= MAX_RESOURCE_DEPTH && MAX_RESOURCE_DEPTH < MAX_WALK_DEPTH,
        "580 resource table depth {main_depth} exceeds bound {MAX_RESOURCE_DEPTH}/{MAX_WALK_DEPTH}"
    );
    for profile in crate::profile::PROFILES {
        let d = check_table_depth_bounded(profile.tables.resources)
            .expect("profile resource table must be acyclic");
        assert!(
            d <= MAX_RESOURCE_DEPTH && MAX_RESOURCE_DEPTH < MAX_WALK_DEPTH,
            "profile {} resource table depth {d} exceeds bound {MAX_RESOURCE_DEPTH}/{MAX_WALK_DEPTH}",
            profile.version
        );
    }
}

#[test]
fn constructor_internal_children_enforce_max_resource_depth() {
    #[derive(Clone, Copy)]
    enum Mode {
        None,
        UnderOuter,
        ChainedUnderParent,
    }
    struct InternalSpawningAlloc {
        mode: Mode,
        spawned: Vec<u32>,
        destroyed: Vec<u32>,
    }
    impl Objects for InternalSpawningAlloc {
        fn construct(
            &mut self,
            object: &ObjectRef,
            _: &'static ResourceDescriptor,
            _: &mut [u8],
            scope: &Scope,
        ) -> NvStatus {
            match self.mode {
                Mode::None => status::OK,
                Mode::UnderOuter => {
                    let Some(child) = (scope.internal)(object.handle, 0x05) else {
                        return status::INSUFFICIENT_RESOURCES;
                    };
                    self.spawned.push(child);
                    status::OK
                }
                Mode::ChainedUnderParent => {
                    let Some(mid) = (scope.internal)(object.parent, 0x05) else {
                        return status::INSUFFICIENT_RESOURCES;
                    };
                    let Some(leaf) = (scope.internal)(mid, 0x05) else {
                        return status::INSUFFICIENT_RESOURCES;
                    };
                    self.spawned.push(mid);
                    self.spawned.push(leaf);
                    status::OK
                }
            }
        }
        fn destruct(&mut self, object: &ObjectRef) {
            self.destroyed.push(object.handle);
        }
        fn control(
            &mut self,
            _: &Caller,
            _: &ObjectRef,
            _: &ControlMethod,
            _: &mut [u8],
        ) -> NvStatus {
            status::OK
        }
    }

    let mut server: Server<4, 32> = Server::new();
    let mut objects = InternalSpawningAlloc {
        mode: Mode::None,
        spawned: Vec::new(),
        destroyed: Vec::new(),
    };
    let client = client(&mut server, &mut objects);
    let mut params = [0u8; 24];

    // Build a chain of depth 1..=7 (`chain[k]` is at depth `k + 1`).
    let mut chain = Vec::new();
    let mut parent = client;
    for depth in 1..MAX_RESOURCE_DEPTH {
        let mut req = Alloc {
            root: client,
            parent,
            new: 0x6000 + u32::from(depth),
            class: 0x05,
            flags: 0,
        };
        assert_eq!(
            server.alloc(&CALLER, &mut req, true, &mut params, &mut objects),
            status::OK
        );
        chain.push(req.new);
        parent = req.new;
    }
    let depth6 = chain[usize::from(MAX_RESOURCE_DEPTH - 3)];
    let depth7 = chain[usize::from(MAX_RESOURCE_DEPTH - 2)];

    // 1) Internal child under the outer resource:
    //    - outer at depth 8 (parent at depth 7) -> internal child would be depth 9 -> rejected.
    objects.mode = Mode::UnderOuter;
    let mut over_deep_outer = Alloc {
        root: client,
        parent: depth7,
        new: 0x6100,
        class: 0x05,
        flags: 0,
    };
    assert_eq!(
        server.alloc(
            &CALLER,
            &mut over_deep_outer,
            true,
            &mut params,
            &mut objects
        ),
        status::INVALID_OBJECT_PARENT
    );
    assert!(server.object(client, 0x6100).is_none());
    assert!(objects.spawned.is_empty());

    //    - outer at depth 7 (parent at depth 6) -> internal child at depth 8 -> accepted.
    let mut exact_outer = Alloc {
        root: client,
        parent: depth6,
        new: 0x6101,
        class: 0x05,
        flags: 0,
    };
    assert_eq!(
        server.alloc(&CALLER, &mut exact_outer, true, &mut params, &mut objects),
        status::OK
    );
    let outer_child = objects.spawned.pop().expect("internal child created");
    assert!(server.object(client, 0x6101).is_some());
    assert!(server.object(client, outer_child).is_some());

    // 2) Chained internal children (`mid` under `object.parent`, `leaf` under `mid`):
    //    - parent at depth 7 -> `mid` depth 8, `leaf` would be depth 9 -> rejected with nothing
    //      committed (neither outer nor `mid`).
    objects.mode = Mode::ChainedUnderParent;
    let count_before = server.resource_count();
    let mut over_deep_chain = Alloc {
        root: client,
        parent: depth7,
        new: 0x6200,
        class: 0x05,
        flags: 0,
    };
    assert_eq!(
        server.alloc(
            &CALLER,
            &mut over_deep_chain,
            true,
            &mut params,
            &mut objects
        ),
        status::INVALID_OBJECT_PARENT
    );
    assert!(server.object(client, 0x6200).is_none());
    assert_eq!(server.resource_count(), count_before);
    assert!(objects.spawned.is_empty());

    //    - parent at depth 6 -> `mid` depth 7, `leaf` depth 8 -> accepted.
    let mut exact_chain = Alloc {
        root: client,
        parent: depth6,
        new: 0x6201,
        class: 0x05,
        flags: 0,
    };
    assert_eq!(
        server.alloc(&CALLER, &mut exact_chain, true, &mut params, &mut objects),
        status::OK
    );
    assert_eq!(objects.spawned.len(), 2);
    let mid = objects.spawned[0];
    let leaf = objects.spawned[1];
    assert!(server.object(client, 0x6201).is_some());
    assert!(server.object(client, mid).is_some());
    assert!(server.object(client, leaf).is_some());

    // Client teardown destroys every internal descendant strictly before its ancestor.
    let freed = server.free(&CALLER, client, client, &mut objects);
    assert_eq!(freed.status, status::OK);
    let pos = |h: u32| {
        objects
            .destroyed
            .iter()
            .position(|&x| x == h)
            .expect("handle destroyed")
    };
    assert!(pos(outer_child) < pos(0x6101));
    assert!(pos(0x6101) < pos(depth6));
    assert!(pos(leaf) < pos(mid));
    assert!(pos(mid) < pos(depth6));
    assert!(pos(depth7) < pos(depth6));
    assert!(pos(depth6) < pos(client));
}

#[test]
fn only_memory_from_after_the_context_creation_is_the_programs() {
    let mut server: Server<4, 16> = Server::new();
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let (ready, other) = (
        client(&mut server, &mut objects),
        client(&mut server, &mut objects),
    );
    assert!(!server.is_program_memory(ready, 0x5c00_008f), "still busy");
    server.context_ready(ready, 0x5c00_008d);
    assert!(!server.is_program_memory(ready, 0x5c00_000b));
    assert!(!server.is_program_memory(ready, 0x5c00_008d));
    assert!(server.is_program_memory(ready, 0x5c00_008f));
    assert!(!server.is_program_memory(other, 0x5c00_008f));
    assert!(!server.is_program_memory(0x1234, 0x5c00_008f), "no client");
}

#[test]
fn older_context_ready_generation_does_not_overwrite_newer_boundary() {
    let mut server: Server<4, 16> = Server::new();
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let c = client(&mut server, &mut objects);
    let gen_a = server.begin_context_ready(c);
    let gen_b = server.begin_context_ready(c);
    assert!(gen_b > gen_a && gen_a != 0);

    // B publishes first with handle 20; A completes later with handle 10 -> 20 stays library memory.
    server.context_ready_at(c, 20, gen_b);
    server.context_ready_at(c, 10, gen_a);
    assert!(!server.is_program_memory(c, 20));
    assert!(server.is_program_memory(c, 21));

    // A later synchronous enable also supersedes an older deferred enable.
    let gen_c = server.begin_context_ready(c);
    server.context_ready(c, 40);
    server.context_ready_at(c, 30, gen_c);
    assert!(!server.is_program_memory(c, 40));
    assert!(server.is_program_memory(c, 41));
}

/// The CLIENT targets of `NV_ESC_RM_SHARE` stop at 16 per resource: a 17th compose grant to a new client is
/// refused and leaves the earlier grants in place, a grant to a client already named needs no entry whatever that
/// policy's mask, and a plain share starts the list over.
#[test]
fn a_share_list_stops_at_sixteen_policies_and_a_refusal_changes_nothing() {
    let mut server = std::boxed::Box::new(Server::<20, 64>::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let root = client_for(&mut server, &mut objects, &CALLER);
    assert_eq!(
        child(&mut server, &mut objects, root, root, 0x200, 0xcb33),
        status::OK
    );
    let stranger = Caller {
        owner: 8,
        pid: 99,
        ..CALLER
    };
    let clients: Vec<u32> = (0..17)
        .map(|_| client_for(&mut server, &mut objects, &stranger))
        .collect();
    let share = |server: &mut Server<20, 64>, dst: u32, action: u16, mask: u32| {
        server.share_resource(&CALLER, root, 0x200, dst, 3, action, mask)
    };
    // a plain share starts the list with no policy copied (a first COMPOSE would copy the client's active list)
    assert_eq!(
        share(&mut server, clients[0], 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    for &dst in &clients[1..15] {
        assert_eq!(share(&mut server, dst, 4, ACCESS_DUP_OBJECT), status::OK);
    }
    // the 16th names its client with no right yet; composing the dup right onto it takes no new entry
    assert_eq!(share(&mut server, clients[15], 4, 0), status::OK);
    assert!(!server.may_dup_from(&stranger, clients[15], root, 0x200));
    assert_eq!(
        share(&mut server, clients[15], 4, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, clients[15], root, 0x200));
    assert_eq!(
        share(&mut server, clients[3], 4, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert_eq!(
        share(&mut server, clients[16], 4, ACCESS_DUP_OBJECT),
        status::INSUFFICIENT_RESOURCES
    );
    for &dst in &clients[..16] {
        assert!(server.may_dup_from(&stranger, dst, root, 0x200));
    }
    assert!(!server.may_dup_from(&stranger, clients[16], root, 0x200));
    // a revoke that leaves a policy with no right removes it, so a new client fits again
    assert_eq!(
        share(&mut server, clients[0], 5, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(!server.may_dup_from(&stranger, clients[0], root, 0x200));
    assert_eq!(
        share(&mut server, clients[16], 4, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, clients[16], root, 0x200));
    // A plain share replaces the list.
    assert_eq!(
        share(&mut server, clients[0], 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, clients[0], root, 0x200));
    assert!(!server.may_dup_from(&stranger, clients[1], root, 0x200));
}

/// A plain share clears the resource's own list before it inserts (`clientShareResource_IMPL`: `listClear`, then
/// `rsShareListInsert`), so replacing a policy reuses its slot and allocates nothing more.
#[test]
fn a_replacing_share_reuses_the_slot_of_the_list_it_clears() {
    let (mut server, _objects, owner, root, b, c, stranger) = share_fixture();
    assert_eq!(
        server.share_resource(&owner, root, 0x101, b, 3, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    let slots = server.share_policy_slots();
    for dst in [c, b, c] {
        assert_eq!(
            server.share_resource(&owner, root, 0x101, dst, 3, 0, ACCESS_DUP_OBJECT),
            status::OK
        );
        assert_eq!(server.share_policy_slots(), slots);
        assert!(server.may_dup_from(&stranger, dst, root, 0x101));
        assert!(!server.may_dup_from(&stranger, if dst == b { c } else { b }, root, 0x101));
    }
}

/// The share list of a freed resource goes with it: an object that later takes its handle (and slot) is not shared.
#[test]
fn a_freed_resource_takes_its_share_list_along() {
    let mut server = std::boxed::Box::new(Server::<4, 64>::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let mut request = Alloc {
        root: 0,
        parent: 0,
        new: 0,
        class: 0x41,
        flags: 0,
    };
    assert_eq!(
        server.alloc(&CALLER, &mut request, false, &mut [], &mut objects),
        status::OK
    );
    let root = request.new;
    assert_eq!(
        child(&mut server, &mut objects, root, root, 0x200, 0xcb33),
        status::OK
    );
    let stranger = Caller {
        owner: 8,
        pid: 99,
        ..CALLER
    };
    let dst = client_for(&mut server, &mut objects, &stranger);
    assert_eq!(
        server.share_resource(&CALLER, root, 0x200, dst, 3, 4, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, dst, root, 0x200));
    server.free(&CALLER, root, 0x200, &mut objects);
    assert_eq!(
        child(&mut server, &mut objects, root, root, 0x200, 0xcb33),
        status::OK
    );
    assert!(!server.may_dup_from(&stranger, dst, root, 0x200));
}

/// `rsAccessGetActiveShareList` (rs_access_map.c): one list decides. A plain share on an object replaces what its
/// client's list shares; its first COMPOSE copies the client's list, REQUIRE policies included; a modified list on a
/// parent covers the children that never shared.
#[test]
fn an_object_uses_one_active_share_list() {
    let mut server = std::boxed::Box::new(Server::<4, 64>::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let owner = Caller { owner: 8, ..CALLER };
    let root = subdevice_tree(&mut server, &mut objects, &owner);
    let allowed = subdevice_tree(&mut server, &mut objects, &CALLER);
    let other = subdevice_tree(&mut server, &mut objects, &CALLER);
    let stranger = Caller {
        owner: 9,
        pid: 99,
        ..CALLER
    };
    let inherit =
        |server: &mut Server<4, 64>, objects: &mut AnyClass, target: u32, kind: u16, action: u8| {
            let mut p = [0u8; 12];
            p[0..4].copy_from_slice(&target.to_le_bytes());
            p[4..8].copy_from_slice(&ACCESS_DUP_OBJECT.to_le_bytes());
            p[8..10].copy_from_slice(&kind.to_le_bytes());
            p[10] = action;
            server.control(
                &owner,
                &Control {
                    client: root,
                    object: root,
                    cmd: 0xd04,
                    flags: 0,
                    params_size: 12,
                    pointer_nonnull: true,
                },
                &mut p,
                &EMPTY,
                objects,
                &mut UserWrites::default(),
            )
        };
    // the client shares with everyone; a plain CLIENT share on the subdevice replaces that for it, not for its parent
    assert_eq!(inherit(&mut server, &mut objects, 0, 1, 0), status::OK);
    assert!(server.may_dup_from(&stranger, other, root, 0x101));
    assert_eq!(
        server.share_resource(&owner, root, 0x101, allowed, 3, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, allowed, root, 0x101));
    assert!(!server.may_dup_from(&stranger, other, root, 0x101));
    assert!(server.may_dup_from(&stranger, other, root, 0x100));
    // a REQUIRE naming `allowed` on the client; the device's first COMPOSE copies it with the ALL grant, so the
    // CLIENT grant composed for `other` is withheld as well
    assert_eq!(
        inherit(&mut server, &mut objects, allowed, 3, 6),
        status::OK
    );
    assert_eq!(
        server.share_resource(&owner, root, 0x100, other, 3, 4, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, allowed, root, 0x100));
    assert!(!server.may_dup_from(&stranger, other, root, 0x100));
    // the device's list now covers a new child that never shared, and the client object's handle shares as 0xd04
    assert_eq!(
        alloc_as(
            &mut server,
            &mut objects,
            &owner,
            (root, 0x100, 0x110, 0x90f1),
            &mut std::vec![0u8; resources::parameter_size(0x90f1, true).unwrap() as usize],
        )
        .0,
        status::OK
    );
    assert!(server.may_dup_from(&stranger, allowed, root, 0x110));
    assert!(!server.may_dup_from(&stranger, other, root, 0x110));
    assert_eq!(
        server.share_resource(&owner, root, root, 0, 1, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server
        .share_list(root)
        .is_some_and(|l| l.entries().count() == 1));
}

/// Objects that give every client they create the OS security token of effective uid `.1` (`osGetSecurityToken`).
struct WithEuid(AnyClass, u32);
impl Objects for WithEuid {
    fn construct(
        &mut self,
        object: &ObjectRef,
        descriptor: &'static ResourceDescriptor,
        params: &mut [u8],
        scope: &Scope,
    ) -> NvStatus {
        self.0.construct(object, descriptor, params, scope)
    }
    fn destruct(&mut self, object: &ObjectRef) {
        self.0.destruct(object);
    }
    fn control(
        &mut self,
        caller: &Caller,
        object: &ObjectRef,
        method: &ControlMethod,
        params: &mut [u8],
    ) -> NvStatus {
        self.0.control(caller, object, method, params)
    }
    fn caller_euid(&self) -> u32 {
        self.1
    }
}

fn with_euid(euid: u32) -> WithEuid {
    WithEuid(
        AnyClass {
            destroyed: Vec::new(),
        },
        euid,
    )
}

fn client_of<O: Objects>(server: &mut Server<4, 64>, objects: &mut O, who: &Caller) -> u32 {
    let (st, root) = alloc_as(server, objects, who, (0, 0, 0, 0x41), &mut []);
    assert_eq!(st, status::OK);
    root
}

// RS_SHARE_TYPE_PID compares the processes that created the source and the destination client
// (`cliresShareCallback_IMPL`, client_resource.c:217-231), not the calling one: a file passed to another process
// keeps the client it created, and with it the client's process. With no destination client (a kernel one) the
// calling process counts.
#[test]
fn a_pid_policy_compares_the_processes_that_created_the_two_clients() {
    let mut server = Server::<4, 64>::new();
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let creator = Caller {
        owner: 7,
        pid: 200,
        ..CALLER
    };
    let src = subdevice_tree(&mut server, &mut objects, &creator);
    let passed = Caller {
        owner: 8,
        pid: 200,
        ..CALLER
    };
    let dst = client_of(&mut server, &mut objects, &passed);
    let receiver = Caller { pid: 300, ..passed };
    let own = client_of(&mut server, &mut objects, &receiver);
    // the server's default list: one PID policy of the dup right (sharing.c:346-353)
    assert!(server.may_dup_from(&receiver, dst, src, 0x101));
    assert!(!server.may_dup_from(&receiver, own, src, 0x101));
    assert_eq!(
        server.may_share(&receiver, src, 0x101),
        Err(status::INSUFFICIENT_PERMISSIONS)
    );
}

// RS_SHARE_TYPE_OS_SECURITY_TOKEN matches a destination client whose token has the source token's effective uid or
// process (`osValidateClientTokens`, os.c:3907-3931); a client with no token matches nothing.
#[test]
fn an_os_security_token_policy_matches_the_uid_or_the_process_of_the_token() {
    let mut server = Server::<4, 64>::new();
    let creator = Caller {
        owner: 7,
        pid: 200,
        ..CALLER
    };
    let src = subdevice_tree(&mut server, &mut with_euid(1000), &creator);
    let stranger = Caller {
        owner: 9,
        pid: 300,
        ..CALLER
    };
    let same_user = client_of(&mut server, &mut with_euid(1000), &stranger);
    let other_user = client_of(&mut server, &mut with_euid(1001), &stranger);
    let no_token = client_of(&mut server, &mut with_euid(NO_EUID), &stranger);
    // a plain share leaves the token policy alone on the subdevice
    assert_eq!(
        server.share_resource(&creator, src, 0x101, 0, 2, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, same_user, src, 0x101));
    assert!(!server.may_dup_from(&stranger, other_user, src, 0x101));
    assert!(!server.may_dup_from(&stranger, no_token, src, 0x101));
    // a kernel destination compares with the calling process's token: its process, here
    assert_eq!(
        server.may_share(&stranger, src, 0x101),
        Err(status::INSUFFICIENT_PERMISSIONS)
    );
    // the creator's process, from another file: matched by the process, for a kernel destination too
    let same_process = Caller {
        owner: 9,
        pid: 200,
        ..CALLER
    };
    assert!(server.may_share(&same_process, src, 0x101).is_ok());
    // and with another known euid
    let mut server = Server::<4, 64>::new();
    let src = subdevice_tree(&mut server, &mut with_euid(1000), &creator);
    assert_eq!(
        server.share_resource(&creator, src, 0x101, 0, 2, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    let same_process_client = client_of(&mut server, &mut with_euid(1001), &same_process);
    assert!(server.may_dup_from(&stranger, same_process_client, src, 0x101));
}

// SMC_PARTITION and GPU policies follow the class of the shared object: a REQUIRE is met by one that is no
// GpuResource (resource.c:116-129); on a GpuResource, GPU matches a dup under the source's device, and with MIG not in
// use a SMC_PARTITION REQUIRE is met while any other SMC_PARTITION policy is a GPU one (gpu_resource.c:190-321).
#[test]
fn gpu_and_smc_partition_policies_follow_the_class_of_the_object() {
    let (mut server, mut objects, owner, root, b, _c, stranger) = share_fixture();
    // a context DMA (0x2) is an RmResource and no GpuResource; the subdevice (0x101) is a GpuResource
    let size = resources::parameter_size(0x2, true).unwrap() as usize;
    let mut params = std::vec![0u8; size];
    assert_eq!(
        alloc_as(
            &mut server,
            &mut objects,
            &owner,
            (root, 0x100, 0x200, 0x2),
            &mut params
        )
        .0,
        status::OK
    );
    let on_client = |server: &mut Server<4, 64>, kind: u16, action: u16| {
        server.share_resource(&owner, root, root, 0, kind, action, ACCESS_DUP_OBJECT)
    };
    let dup = |server: &Server<4, 64>, object: u32, same_device: bool| {
        server.may_dup_from_device(&stranger, b, root, object, same_device)
    };
    for kind in [5, 6] {
        // an ALL grant with a REQUIRE of the type composed on
        assert_eq!(on_client(&mut server, 1, 0), status::OK);
        assert_eq!(on_client(&mut server, kind, 6), status::OK);
        assert!(dup(&server, 0x200, false), "{kind}");
        assert_eq!(dup(&server, 0x101, false), kind == 5, "{kind}");
        assert!(dup(&server, 0x101, true), "{kind}");
        // the type as a grant
        assert_eq!(on_client(&mut server, kind, 0), status::OK);
        assert!(!dup(&server, 0x200, true), "{kind}");
        assert!(!dup(&server, 0x101, false), "{kind}");
        assert!(dup(&server, 0x101, true), "{kind}");
    }
}

// The NVOC id of an object is stored from the R580 descriptors under every interface, so its class is read from the
// R580 ancestry with a driver profile active too: 0x85b6 (0x11fe08), a GpuResource the profile's table does not name.
#[test]
fn a_gpu_policy_reads_the_class_of_the_object_from_the_stored_descriptor_under_a_profile() {
    use crate::rmapi::abi;
    let (mut server, mut objects, owner, root, b, _c, stranger) = share_fixture();
    assert_eq!(
        alloc_as(
            &mut server,
            &mut objects,
            &owner,
            (root, 0x101, 0x300, 0x85b6),
            &mut []
        )
        .0,
        status::OK
    );
    assert_eq!(
        server.share_resource(&owner, root, root, 0, 6, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    abi::set_thread_override(Some(abi::Abi::Gmc));
    let same = server.may_dup_from_device(&stranger, b, root, 0x300, true);
    let other = server.may_dup_from_device(&stranger, b, root, 0x300, false);
    abi::set_thread_override(None);
    assert!(same);
    assert!(!other);
}

#[test]
fn share_resource_validates_policy_args_before_object_lookup() {
    let (mut server, _objects, owner, root, b, _c, stranger) = share_fixture();
    let missing = 0xdead_beef;
    // Ownership check still runs first.
    assert_eq!(
        server.share_resource(&stranger, root, missing, 0, 99, 0x8, ACCESS_DUP_OBJECT),
        status::INVALID_CLIENT
    );
    // Invalid action, share_type, and zero non-revoke CLIENT target report INVALID_ARGUMENT
    // even when the object handle is absent.
    assert_eq!(
        server.share_resource(&owner, root, missing, 0, 1, 0x8, ACCESS_DUP_OBJECT),
        status::INVALID_ARGUMENT
    );
    assert_eq!(
        server.share_resource(
            &owner,
            root,
            missing,
            0,
            crate::rmapi::client::SHARE_TYPE_MAX,
            0,
            ACCESS_DUP_OBJECT
        ),
        status::INVALID_ARGUMENT
    );
    assert_eq!(
        server.share_resource(&owner, root, missing, 0, 99, 0, ACCESS_DUP_OBJECT),
        status::INVALID_ARGUMENT
    );
    assert_eq!(
        server.share_resource(&owner, root, missing, 0, 3, 0, ACCESS_DUP_OBJECT),
        status::INVALID_ARGUMENT
    );
    // Valid args on an absent handle still report OBJECT_NOT_FOUND (including a nonzero
    // nonexistent CLIENT target and a CLIENT revoke with target 0).
    assert_eq!(
        server.share_resource(&owner, root, missing, 0xc1d0_9999, 3, 0, ACCESS_DUP_OBJECT),
        status::OBJECT_NOT_FOUND
    );
    assert_eq!(
        server.share_resource(&owner, root, missing, 0, 3, 1, ACCESS_DUP_OBJECT),
        status::OBJECT_NOT_FOUND
    );
    // On an existing handle, a nonzero nonexistent CLIENT target still reports
    // INVALID_OBJECT_HANDLE, while a live target succeeds.
    assert_eq!(
        server.share_resource(&owner, root, 0x101, 0xc1d0_9999, 3, 0, ACCESS_DUP_OBJECT),
        status::INVALID_OBJECT_HANDLE
    );
    assert_eq!(
        server.share_resource(&owner, root, 0x101, b, 3, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
}

/// Refused to every caller outside RM: INTERNAL, or none of PRIVILEGED, NON_PRIVILEGED and INTERNAL (kernel-only).
fn refused_outside_rm(flags: u32) -> bool {
    flags & 0x80 != 0 || flags & 0x8c == 0
}

/// `r620_refused_resized_control` is complete and exact against the closed tables: every control refused to callers
/// outside RM in the 580.178.04 table and in an R620 profile's table, whose size differs between them, is listed with
/// that profile's size, and every listed control is such a control in every R620 profile.
#[test]
fn r620_refused_resized_controls_match_the_profiles() {
    use crate::profile::PROFILES;
    use crate::rmapi::abi::{self, Abi};
    let r580 = abi::tables(Abi::R580).methods;
    let r620: Vec<_> = PROFILES.iter().filter(|p| p.major() >= 620).collect();
    assert!(r620.len() >= 2, "the R620 profiles are compiled in");
    // 4,104 bytes in 580.178.04 and 620.73.04, 4,112 in 620.85.02: a major names no one size (left out)
    const EXCLUDED: u32 = 0x2080_0ac6;
    let mut listed = 0;
    for old in r580 {
        let entry = r620_refused_resized_control(old.id);
        if entry.is_some() {
            listed += 1;
            assert!(refused_outside_rm(old.flags), "{:#x} 580 flags", old.id);
        }
        for prof in &r620 {
            let new = prof.tables.methods.iter().find(|m| m.id == old.id);
            let changed = new.is_some_and(|new| {
                refused_outside_rm(old.flags)
                    && refused_outside_rm(new.flags)
                    && new.param_size != old.param_size
            });
            if let Some(size) = entry {
                let new = new.unwrap_or_else(|| panic!("{:#x} not in {}", old.id, prof.version));
                assert!(
                    refused_outside_rm(new.flags),
                    "{:#x} {}",
                    old.id,
                    prof.version
                );
                assert_eq!(new.param_size, size, "{:#x} {}", old.id, prof.version);
                assert_ne!(old.param_size, size, "{:#x}", old.id);
            } else if changed && old.id != EXCLUDED {
                panic!(
                    "{:#x} changed size in {} and is not listed",
                    old.id, prof.version
                );
            }
        }
    }
    assert_eq!(listed, 31);
    assert_eq!(r620_refused_resized_control(EXCLUDED), None);
}

/// `NV2080_CTRL_CMD_INTERNAL_DISPLAY_GET_STATIC_INFO` (0x2080_0a01, INTERNAL) is 36 bytes in 580.178.04 and 32 in
/// 620 (`bFbRemapperEnabled` removed). Under the 580.178.04 interface the server takes both sizes from a user caller,
/// which is refused either way (the control node holds the size to the caller's release); a kernel caller, whose
/// block reaches the 580 handler, has the 580 size alone. Under the 620.85.02 profile only 32 is the size.
#[test]
fn internal_display_static_info_size_follows_the_interface() {
    use crate::profile::{self, v620_85_02};
    use crate::rmapi::abi::{self, Abi};
    const CMD: u32 = 0x2080_0a01;
    let kernel = Caller {
        owner: KERNEL_MODESET_OWNER,
        ..CALLER
    };
    let mut server = Server::<4, 64>::new();
    let mut objects = Reached(0);
    let user_root = subdevice_tree(&mut server, &mut objects, &CALLER);
    let mut kernel_server = Server::<4, 64>::new();
    let kernel_root = subdevice_tree(&mut kernel_server, &mut objects, &kernel);
    objects.0 = 0;

    abi::set_thread_override(Some(Abi::R580));
    let r580 = [32, 36, 40].map(|size| {
        (
            subdevice_control(&mut server, &mut objects, &CALLER, user_root, CMD, size),
            subdevice_control(
                &mut kernel_server,
                &mut objects,
                &kernel,
                kernel_root,
                CMD,
                size,
            ),
        )
    });
    let r580_reached = objects.0;
    profile::set_thread_override(Some(Some(&v620_85_02::PROFILE)));
    abi::set_thread_override(Some(Abi::Gmc));
    let gmc = [32, 36]
        .map(|size| subdevice_control(&mut server, &mut objects, &CALLER, user_root, CMD, size));
    abi::set_thread_override(None);
    profile::set_thread_override(None);

    assert_eq!(
        r580,
        [
            (status::NOT_SUPPORTED, status::INVALID_ARGUMENT),
            (status::NOT_SUPPORTED, status::OK),
            (status::INVALID_ARGUMENT, status::INVALID_ARGUMENT),
        ]
    );
    // only the 36-byte kernel call reached the object layer
    assert_eq!(r580_reached, 1);
    assert_eq!(gmc, [status::NOT_SUPPORTED, status::INVALID_ARGUMENT]);
    assert_eq!(objects.0, 1);
}

fn client_control(
    server: &mut Server<4, 64>,
    who: &Caller,
    root: u32,
    cmd: u32,
    params: &mut [u8],
) -> NvStatus {
    let control = Control {
        client: root,
        object: root,
        cmd,
        flags: 0,
        params_size: params.len() as u32,
        pointer_nonnull: true,
    };
    server.control(
        who,
        &control,
        params,
        &EMPTY,
        &mut NoObjects,
        &mut UserWrites::default(),
    )
}

fn handle_info(
    server: &mut Server<4, 64>,
    root: u32,
    object: u32,
    index: u32,
) -> (NvStatus, Vec<u8>) {
    let mut params = std::vec![0xa5u8; 16];
    params[0..4].copy_from_slice(&object.to_le_bytes());
    params[4..8].copy_from_slice(&index.to_le_bytes());
    let st = client_control(server, &CALLER, root, 0xd02, &mut params);
    (st, params)
}

/// `cliresCtrlCmdClientGetHandleInfo_IMPL` (620.85.02 `client_resource.c:5620-5649`): the object is looked up in
/// the calling client; PARENT writes the parent handle (0 for the client) into the low word of `data`, CLASSID the
/// external class as a u64.
#[test]
fn client_get_handle_info_reports_parent_and_class() {
    let mut server: Server<4, 64> = Server::new();
    let root = subdevice_tree(&mut server, &mut Reached(0), &CALLER);
    let word =
        |params: &[u8], at: usize| u32::from_le_bytes(params[at..at + 4].try_into().unwrap());
    let (st, params) = handle_info(&mut server, root, 0xa5a5_a5a5, 1);
    assert_eq!(st, status::OBJECT_NOT_FOUND);
    assert!(params[8..].iter().all(|byte| *byte == 0xa5));
    for (object, parent) in [(0x101, 0x100), (0x100, root), (root, 0)] {
        let (st, params) = handle_info(&mut server, root, object, 1);
        assert_eq!(st, status::OK, "{object:#x}");
        assert_eq!(word(&params, 8), parent, "{object:#x}");
        assert_eq!(
            word(&params, 12),
            0xa5a5_a5a5,
            "{object:#x}: hResult is the low word"
        );
    }
    for (object, class) in [(0x101, 0x2080u64), (0x100, 0x80), (root, 0x41)] {
        let (st, params) = handle_info(&mut server, root, object, 2);
        assert_eq!(st, status::OK, "{object:#x}");
        assert_eq!(u64::from_le_bytes(params[8..16].try_into().unwrap()), class);
    }
    for index in [0, 3, 0xa5a5_a5a5] {
        let (st, params) = handle_info(&mut server, root, 0x101, index);
        assert_eq!(st, status::INVALID_ARGUMENT, "index {index:#x}");
        assert!(params[8..].iter().all(|byte| *byte == 0xa5));
    }
}

/// `cliresCtrlCmdClientGetChildHandle_IMPL` (620.85.02 `client_resource.c:5757-5780`): the first direct child of
/// the NVOC class, else OBJECT_NOT_FOUND with `hObject` left alone.
#[test]
fn client_get_child_handle_finds_a_direct_child_by_nvoc_class() {
    let mut server: Server<4, 64> = Server::new();
    let root = subdevice_tree(&mut server, &mut Reached(0), &CALLER);
    let internal = |class: u32| resources::lookup(class).unwrap().internal_class;
    let size = resources::parameter_size(0x2080, true).unwrap() as usize;
    let (st, _) = alloc_as(
        &mut server,
        &mut Reached(0),
        &CALLER,
        (root, 0x100, 0x99, 0x2080),
        &mut std::vec![0u8; size],
    );
    assert_eq!(st, status::OK);
    for (parent, class_id, expected, found) in [
        (0xa5a5_a5a5, internal(0x80), status::OBJECT_NOT_FOUND, None),
        (root, internal(0x80), status::OK, Some(0x100u32)),
        // the lowest handle of the class
        (0x100, internal(0x2080), status::OK, Some(0x99)),
        // only direct children
        (root, internal(0x2080), status::OBJECT_NOT_FOUND, None),
        // the NVOC class, not the external one
        (root, 0x80, status::OBJECT_NOT_FOUND, None),
    ] {
        let mut params = std::vec![0xa5u8; 12];
        params[0..4].copy_from_slice(&parent.to_le_bytes());
        params[4..8].copy_from_slice(&class_id.to_le_bytes());
        let st = client_control(&mut server, &CALLER, root, 0xd05, &mut params);
        assert_eq!(st, expected, "{parent:#x} {class_id:#x}");
        let handle = u32::from_le_bytes(params[8..12].try_into().unwrap());
        assert_eq!(
            handle,
            found.unwrap_or(0xa5a5_a5a5),
            "{parent:#x} {class_id:#x}"
        );
    }
}

/// A resource the server inserts itself (`alloc_internal_resource`: SEMAPHORE_SURFACE REF_MEMORY's dup of the
/// semaphore memory, `semsurfCtrlCmdRefMemory_IMPL`, 620.85.02 `sem_surf.c:1005-1030`, a `DupObject` that keeps
/// the source's NVOC class) carries the NVOC class of its external class, so GET_CHILD_HANDLE (0xd05) finds it by
/// that id under either interface, and an external class it has no descriptor for is refused.
#[test]
fn internal_resource_is_found_by_its_nvoc_class() {
    use crate::rmapi::abi;
    for abi in [abi::Abi::R580, abi::Abi::Gmc] {
        abi::set_thread_override(Some(abi));
        let mut server: Server<4, 64> = Server::new();
        let root = subdevice_tree(&mut server, &mut Reached(0), &CALLER);
        for (index, class) in [0x3eu32, 0x3f, 0x40, 0x50a0, 0x71].into_iter().enumerate() {
            let nvoc = resources::lookup(class).unwrap().internal_class;
            let mut handle = 0x5000 + index as u32;
            assert!(server
                .alloc_internal_resource(root, 0x100, &mut handle, class)
                .is_ok());
            assert_eq!(
                server.resource_meta(root, handle),
                Some((class, nvoc, false)),
                "{abi:?} {class:#x}"
            );
            let mut params = std::vec![0xa5u8; 12];
            params[0..4].copy_from_slice(&0x100u32.to_le_bytes());
            params[4..8].copy_from_slice(&nvoc.to_le_bytes());
            let st = client_control(&mut server, &CALLER, root, 0xd05, &mut params);
            assert_eq!(st, status::OK, "{abi:?} {class:#x}");
            assert_eq!(
                u32::from_le_bytes(params[8..12].try_into().unwrap()),
                handle,
                "{abi:?} {class:#x}"
            );
        }
        let mut handle = 0x5100;
        assert_eq!(
            server
                .alloc_internal_resource(root, 0x100, &mut handle, 0xdead)
                .err(),
            Some(status::INVALID_CLASS)
        );
        assert_eq!(server.resource_meta(root, 0x5100), None);
        abi::set_thread_override(None);
    }
}

/// `cliresCtrlCmdSystemGetPrivilegedStatus_IMPL` (620.85.02 `client_resource.c:5116-5146`): PRIV_USER (1) from
/// administrator up, KERNEL_HANDLE (2) for the kernel, PRIV_HANDLE (4) for an administrator's client that is not
/// `NV01_ROOT_NON_PRIV`.
#[test]
fn privileged_status_follows_the_caller_and_the_client_class() {
    let admin = Caller {
        admin: true,
        ..CALLER
    };
    let kernel = Caller {
        owner: KERNEL_MODESET_OWNER,
        ..CALLER
    };
    for (who, class, expected) in [
        (CALLER, 0x41u32, 0u8),
        (CALLER, 0x1, 0),
        (admin, 0x41, 5),
        (admin, 0x0, 5),
        (admin, 0x1, 1),
        (kernel, 0x41, 7),
        (kernel, 0x1, 3),
    ] {
        let mut server: Server<4, 64> = Server::new();
        let (st, root) = alloc_as(&mut server, &mut NoObjects, &who, (0, 0, 0, class), &mut []);
        assert_eq!(st, status::OK);
        let mut flags = [0xa5u8; 1];
        assert_eq!(
            client_control(&mut server, &who, root, 0x135, &mut flags),
            status::OK
        );
        assert_eq!(
            flags,
            [expected],
            "class {class:#x} admin {} kernel {}",
            who.admin,
            who.is_kernel()
        );
    }
}

#[test]
fn ambiguous_gsp_free_suspends_share_policies_and_confirmed_realloc_resets_cleanly() {
    let (mut server, mut objects, owner, root, b, c, stranger) = share_fixture();
    // Client-wide grant plus explicit grant on 0x101.
    assert_eq!(
        server.share_resource(&owner, root, root, 0, 1, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, b, root, 0x100));
    assert!(server.may_dup_from(&stranger, b, root, 0x101));

    // Add a child under 0x101 so subtree suspension and retained-child reset are exercised.
    let size = resources::parameter_size(0x2, true).unwrap() as usize;
    let mut params = std::vec![0u8; size];
    assert_eq!(
        alloc_as(
            &mut server,
            &mut objects,
            &owner,
            (root, 0x101, 0x200, 0x2),
            &mut params
        )
        .0,
        status::OK
    );
    assert!(server.may_dup_from(&stranger, b, root, 0x200));

    // Ambiguous free of 0x101 suspends both 0x101 and its child 0x200 while leaving sibling
    // 0x100 accessible to `b` and owner access intact.
    assert!(server.reserve_share_suspended(2));
    server.suspend_share_policy_subtree(root, 0x101);
    assert!(!server.may_dup_from(&stranger, b, root, 0x101));
    assert!(!server.may_dup_from(&stranger, b, root, 0x200));
    assert!(server.may_dup_from(&owner, root, root, 0x101));
    assert!(server.may_dup_from(&stranger, b, root, 0x100));

    // Reallocating 0x101 under the same parent while child 0x200 remains sets
    // pending_policy_reset and keeps 0x101 fail-closed until 0x200 is freed.
    server.clear_share_suspended(root, 0x101);
    server.reset_confirmed_share_policy(root, 0x100, 0x101);
    assert!(!server.may_dup_from(&stranger, b, root, 0x101));
    assert!(server.free_object(root, 0x200, &mut objects));
    assert!(server.may_dup_from(&stranger, b, root, 0x101));

    // Reallocating 0x101 while its ancestor 0x100 is suspended keeps 0x101 fail-closed
    // until 0x100's suspension clears.
    server.suspend_share_policy_subtree(root, 0x100);
    server.reset_confirmed_share_policy(root, 0x100, 0x101);
    assert!(!server.may_dup_from(&stranger, b, root, 0x101));
    server.clear_share_suspended(root, 0x100);
    // 0x100 still has retained child 0x101, so 0x100 stays fail-closed (pending_policy_reset),
    // while 0x101 itself retries its reset and inherits 0x100's fail-closed list until 0x100
    // has no retained children.
    server.reset_confirmed_share_policy(root, root, 0x100);
    assert!(!server.may_dup_from(&stranger, b, root, 0x100));
    assert!(!server.may_dup_from(&stranger, b, root, 0x101));
    // Re-adding an explicit grant on 0x100 after realloc clears pending_policy_reset and
    // lets 0x101 inherit it (proving 0x101's own reset completed once 0x100 unsuspended).
    assert_eq!(
        server.share_resource(&owner, root, 0x100, b, 3, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, b, root, 0x100));
    assert!(server.may_dup_from(&stranger, b, root, 0x101));

    // Reallocating 0x101 under a different parent drops explicit shares and stays fail-closed.
    assert_eq!(
        server.share_resource(&owner, root, 0x101, c, 3, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, c, root, 0x101));
    server.reset_confirmed_share_policy(root, root, 0x101);
    assert!(!server.may_dup_from(&stranger, c, root, 0x101));
    assert!(!server.may_dup_from(&stranger, b, root, 0x101));

    // Ambiguous client free suspends client 0xd04 ShareList and all resources; clearing a
    // single object handle must never lift root-client suspension.
    assert_eq!(
        server.share_resource(&owner, root, root, 0, 1, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    server.suspend_client_share_policies(root);
    assert!(!server.may_dup_from(&stranger, b, root, 0x100));
    server.clear_share_suspended(root, 0x100);
    server.reset_confirmed_share_policy(root, root, 0x100);
    assert!(!server.may_dup_from(&stranger, b, root, 0x100));
    assert!(server.may_dup_from(&owner, root, root, 0x100));
    assert!(server.free_client_by_handle(root, &mut objects));
    assert!(!server.is_client_share_suspended(root));
}

#[test]
fn suspension_blocks_unmirrored_handles_and_subtree_free_clears_descendants() {
    let (mut server, mut objects, owner, root, b, _c, stranger) = share_fixture();
    let admin = Caller {
        admin: true,
        ..stranger
    };
    let pid_owner = Caller {
        owner: 11,
        pid: 42,
        ..CALLER
    };
    let pid_root = subdevice_tree(&mut server, &mut objects, &pid_owner);
    let same_proc = Caller {
        owner: 12,
        pid: 42,
        ..CALLER
    };
    // Inherited ALL grant on source client.
    assert_eq!(
        server.share_resource(&owner, root, root, 0, 1, 0, ACCESS_DUP_OBJECT),
        status::OK
    );

    // An unmirrored (class-only) handle suspended by an ambiguous free must be denied
    // to non-owner cross-process callers even though src_slot is None, while owner,
    // admin, and same-process exceptions stay intact.
    let legacy_only = 0x5c00_1234u32;
    assert!(server.reserve_share_suspended(2));
    server.suspend_share_policy_subtree(root, legacy_only);
    server.suspend_share_policy_subtree(pid_root, legacy_only);
    assert!(!server.may_dup_from(&stranger, b, root, legacy_only));
    assert!(server.may_dup_from(&owner, root, root, legacy_only));
    assert!(server.may_dup_from(&admin, b, root, legacy_only));
    assert!(server.may_dup_from(&same_proc, b, pid_root, legacy_only));
    server.clear_share_suspended(root, legacy_only);
    assert!(server.may_dup_from(&stranger, b, root, legacy_only));

    // A confirmed parent free clears suspension records for native descendants removed
    // with it, while keeping suspension on handles outside the freed subtree.
    let size = resources::parameter_size(0x2, true).unwrap() as usize;
    let mut params = std::vec![0u8; size];
    assert_eq!(
        alloc_as(
            &mut server,
            &mut objects,
            &owner,
            (root, 0x101, 0x200, 0x2),
            &mut params
        )
        .0,
        status::OK
    );
    let sibling = 0x5c00_5678u32;
    assert!(server.reserve_share_suspended(2));
    server.suspend_share_policy_subtree(root, 0x200);
    server.suspend_share_policy_subtree(root, sibling);
    assert!(!server.may_dup_from(&stranger, b, root, 0x200));
    assert!(!server.may_dup_from(&stranger, b, root, sibling));
    assert!(server.free_object(root, 0x101, &mut objects));
    assert!(!server.is_share_suspended(root, 0x200));
    assert!(server.is_share_suspended(root, sibling));
    // Reusing 0x200 after the parent free does not inherit the stale suspension.
    let mut reused_h = 0x200u32;
    server
        .import_resource(&owner, root, 0x100, &mut reused_h, 0x2, 0x2, false)
        .unwrap();
    assert!(server.may_dup_from(&stranger, b, root, 0x200));

    // Local rollback via `remove_resource` must preserve an existing suspension record.
    let mut temp_h = 0x300u32;
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree(root, temp_h);
    server
        .import_resource(&owner, root, 0x100, &mut temp_h, 0x2, 0x2, false)
        .unwrap();
    server.remove_resource(root, temp_h);
    assert!(server.object(root, temp_h).is_none());
    assert!(server.is_share_suspended(root, temp_h));
    assert!(!server.may_dup_from(&stranger, b, root, temp_h));

    // Once firmware confirms a parent change on a retained slot (0x100 -> root), even a later
    // confirmed reuse back under the recorded parent (0x100) stays fail-closed rather than
    // inheriting policy from the stale Server parent link.
    assert!(server.may_dup_from(&stranger, b, root, 0x200));
    server.reset_confirmed_share_policy(root, root, 0x200);
    assert!(!server.may_dup_from(&stranger, b, root, 0x200));
    server.reset_confirmed_share_policy(root, 0x100, 0x200);
    assert!(!server.may_dup_from(&stranger, b, root, 0x200));

    // When a retained slot has confirmed reparenting from 0x100 to 0x101 and receives an
    // explicit grant, an ambiguous free of 0x100 must NOT treat it as a descendant of 0x100
    // or destroy that grant; an ambiguous free of 0x101 MUST suspend it.
    let mut reparented_h = 0x301u32;
    server
        .import_resource(&owner, root, 0x100, &mut reparented_h, 0x2, 0x2, false)
        .unwrap();
    let mut new_parent_h = 0x101u32;
    server
        .import_resource(&owner, root, root, &mut new_parent_h, 0x80, 0xe0ac20, false)
        .unwrap();
    let confirmed_parent = |c: u32, h: u32| {
        if c == root && h == reparented_h {
            Some(new_parent_h)
        } else if c == root && h == new_parent_h {
            Some(root)
        } else {
            None
        }
    };
    server.reset_confirmed_share_policy_with(root, new_parent_h, reparented_h, confirmed_parent);
    assert_eq!(
        server.share_resource(&owner, root, reparented_h, b, 3, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.may_dup_from_device_with_parent(
        &stranger,
        b,
        root,
        reparented_h,
        false,
        confirmed_parent
    ));
    assert!(server.reserve_share_suspended(2));
    server.suspend_share_policy_subtree_with(root, 0x100, confirmed_parent);
    assert!(server.may_dup_from_device_with_parent(
        &stranger,
        b,
        root,
        reparented_h,
        false,
        confirmed_parent
    ));
    server.suspend_share_policy_subtree_with(root, new_parent_h, confirmed_parent);
    assert!(!server.may_dup_from_device_with_parent(
        &stranger,
        b,
        root,
        reparented_h,
        false,
        confirmed_parent
    ));
    // Freeing the obsolete native parent `0x100` must NOT clear suspension on `reparented_h`
    // because its confirmed parent diverged to `new_parent_h` (outside `0x100`'s subtree).
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree_with(root, reparented_h, confirmed_parent);
    assert!(server.is_share_suspended(root, reparented_h));
    struct ConfirmedTree<F>(F);
    impl<F: Fn(u32, u32) -> Option<u32>> Objects for ConfirmedTree<F> {
        fn construct(
            &mut self,
            _: &ObjectRef,
            _: &'static ResourceDescriptor,
            _: &mut [u8],
            _: &Scope,
        ) -> NvStatus {
            status::OK
        }
        fn destruct(&mut self, _: &ObjectRef) {}
        fn control(
            &mut self,
            _: &Caller,
            _: &ObjectRef,
            _: &ControlMethod,
            _: &mut [u8],
        ) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn class_parent(&self, client: u32, handle: u32) -> Option<u32> {
            (self.0)(client, handle)
        }
    }
    let mut confirmed_objects = ConfirmedTree(confirmed_parent);
    assert!(server.free_object(root, 0x100, &mut confirmed_objects));
    assert!(server.is_share_suspended(root, reparented_h));
    assert!(!server.may_dup_from_device_with_parent(
        &stranger,
        b,
        root,
        reparented_h,
        false,
        confirmed_parent
    ));
}

#[test]
fn unmirrored_child_under_suspended_ancestor_and_compose_preserves_require() {
    let (mut server, _objects, owner, root, b, c, stranger) = share_fixture();
    // Client-wide ALL grant gated by REQUIRE client `b`.
    assert_eq!(
        server.share_resource(&owner, root, root, 0, 1, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert_eq!(
        server.share_resource(
            &owner,
            root,
            root,
            b,
            3,
            (crate::rmapi::client::SHARE_ACTION_COMPOSE
                | crate::rmapi::client::SHARE_ACTION_REQUIRE) as u16,
            ACCESS_DUP_OBJECT
        ),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, b, root, 0x101));
    assert!(!server.may_dup_from(&stranger, c, root, 0x101));

    // Unmirrored child under a suspended parent stays denied via parent_of callback.
    let parent_h = 0x0080_0055u32;
    let child_h = 0x2080_0055u32;
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree(root, parent_h);
    assert!(!server.may_dup_from_device_with_parent(
        &stranger,
        b,
        root,
        child_h,
        false,
        |cl, h| (cl == root && h == child_h).then_some(parent_h),
    ));
    assert!(
        server.may_dup_from_device_with_parent(&owner, root, root, child_h, false, |cl, h| (cl
            == root
            && h == child_h)
            .then_some(parent_h),)
    );

    // Suspending an unmodified resource (0x101) copies inherited REQUIRE as retired, so a
    // COMPOSE ALL grant during suspension cannot admit `c` (or `b` until REQUIRE is re-stated)
    // once suspension clears.
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree(root, 0x101);
    assert_eq!(
        server.share_resource(
            &owner,
            root,
            0x101,
            0,
            1,
            crate::rmapi::client::SHARE_ACTION_COMPOSE as u16,
            ACCESS_DUP_OBJECT
        ),
        status::OK
    );
    server.clear_share_suspended(root, 0x101);
    assert!(!server.may_dup_from(&stranger, c, root, 0x101));
    assert!(!server.may_dup_from(&stranger, b, root, 0x101));
    // Re-stating REQUIRE for `b` lifts the retirement while still excluding `c`.
    assert_eq!(
        server.share_resource(
            &owner,
            root,
            0x101,
            b,
            3,
            (crate::rmapi::client::SHARE_ACTION_COMPOSE
                | crate::rmapi::client::SHARE_ACTION_REQUIRE) as u16,
            ACCESS_DUP_OBJECT
        ),
        status::OK
    );
    assert!(server.may_dup_from(&stranger, b, root, 0x101));
    assert!(!server.may_dup_from(&stranger, c, root, 0x101));
    // A confirmed same-parent reallocation strips the grant made during suspension while keeping
    // the explicit REQUIRE restriction intact (denying both `b` and `c` until re-granted).
    server.reset_confirmed_share_policy(root, 0x100, 0x101);
    assert!(!server.may_dup_from(&stranger, b, root, 0x101));
    assert!(!server.may_dup_from(&stranger, c, root, 0x101));

    // After a parent change clears the prior list, COMPOSE is refused rather than broadening
    // access over an empty list; an explicit non-COMPOSE replacement succeeds.
    server.reset_confirmed_share_policy(root, root, 0x101);
    assert_eq!(
        server.share_resource(
            &owner,
            root,
            0x101,
            0,
            1,
            crate::rmapi::client::SHARE_ACTION_COMPOSE as u16,
            ACCESS_DUP_OBJECT
        ),
        status::INSUFFICIENT_RESOURCES
    );
    // An unmodified child inheriting from incomplete 0x101 also refuses COMPOSE, and
    // suspending that child propagates policy_list_incomplete to the child itself.
    let mut child_h = 0x200u32;
    server
        .import_resource(&owner, root, 0x101, &mut child_h, 0x2, 0x2, false)
        .unwrap();
    assert_eq!(
        server.share_resource(
            &owner,
            root,
            child_h,
            0,
            1,
            crate::rmapi::client::SHARE_ACTION_COMPOSE as u16,
            ACCESS_DUP_OBJECT
        ),
        status::INSUFFICIENT_RESOURCES
    );
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree(root, child_h);
    assert_eq!(
        server.share_resource(
            &owner,
            root,
            child_h,
            0,
            1,
            crate::rmapi::client::SHARE_ACTION_COMPOSE as u16,
            ACCESS_DUP_OBJECT
        ),
        status::INSUFFICIENT_RESOURCES
    );
    assert_eq!(
        server.share_resource(&owner, root, child_h, b, 3, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    // For a diverged slot (Server parent 0x100, confirmed firmware parent `new_parent`),
    // is_share_chain_suspended_with follows the confirmed parent and detects suspension on it.
    let new_parent = 0x0080_0066u32;
    let fw_child = 0x2080_0066u32;
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree(root, new_parent);
    assert!(
        server.is_share_chain_suspended_with(root, fw_child, |cl, h| {
            if cl == root && h == fw_child {
                Some(0x101)
            } else if cl == root && h == 0x101 {
                Some(new_parent)
            } else {
                None
            }
        })
    );
    // And if firmware parent is unknown for the diverged slot, stay fail-closed.
    assert!(
        server.is_share_chain_suspended_with(root, fw_child, |cl, h| {
            (cl == root && h == fw_child).then_some(0x101)
        })
    );
    // Exhausting MAX_RESOURCE_DEPTH without terminating also fails closed.
    assert!(
        server.is_share_chain_suspended_with(root, 0x7000_0001, |cl, h| {
            (cl == root).then_some(h.wrapping_add(1))
        })
    );
    assert_eq!(
        server.share_resource(&owner, root, 0x101, b, 3, 0, ACCESS_DUP_OBJECT),
        status::OK
    );

    // An explicit revoke during suspension leaves 0 live entries on the resource list while
    // marking `explicit_share_policy = true`, so a later confirmed same-parent reuse must NOT
    // reset `share_modified` and restore the client-wide DUP grant.
    let mut rev_h = 0x302u32;
    server
        .import_resource(&owner, root, 0x100, &mut rev_h, 0x2, 0x2, false)
        .unwrap();
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree(root, rev_h);
    assert_eq!(
        server.share_resource(
            &owner,
            root,
            rev_h,
            b,
            3,
            crate::rmapi::client::SHARE_ACTION_REVOKE as u16,
            ACCESS_DUP_OBJECT
        ),
        status::OK
    );
    server.clear_share_suspended(root, rev_h);
    server.reset_confirmed_share_policy(root, 0x100, rev_h);
    assert!(!server.may_dup_from(&stranger, b, root, rev_h));
    // A second suspend + clear + same-parent reuse preserves the explicit REVOKE restriction;
    // only after a plain grant replaces it does suspend + same-parent reuse revert to inherited.
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree(root, rev_h);
    server.clear_share_suspended(root, rev_h);
    server.reset_confirmed_share_policy(root, 0x100, rev_h);
    assert!(!server.may_dup_from(&stranger, b, root, rev_h));
    assert_eq!(
        server.share_resource(&owner, root, rev_h, 0, 1, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree(root, rev_h);
    server.clear_share_suspended(root, rev_h);
    server.reset_confirmed_share_policy(root, 0x100, rev_h);
    assert!(server.may_dup_from(&stranger, b, root, rev_h));

    // A grant issued during suspension must NOT survive confirmed same-parent reuse: the
    // replacement object resets back to `0x100`'s policy (which grants only `b`, not `c`).
    assert_eq!(
        server.share_resource(&owner, root, 0x100, b, 3, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    let mut grant_h = 0x303u32;
    server
        .import_resource(&owner, root, 0x100, &mut grant_h, 0x2, 0x2, false)
        .unwrap();
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree(root, grant_h);
    let old_grant_id = server.resource_instance_id(root, grant_h).unwrap();
    assert_eq!(
        server.share_resource(&owner, root, grant_h, c, 3, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    server.clear_share_suspended(root, grant_h);
    server.reset_confirmed_share_policy(root, 0x100, grant_h);
    assert!(!server.may_dup_from(&stranger, c, root, grant_h));
    assert_ne!(
        server.resource_instance_id(root, grant_h),
        Some(old_grant_id)
    );

    // Plain REQUIRE followed by COMPOSE GRANT during suspension preserves the REQUIRE (and
    // strips the transient grant) on confirmed same-parent reuse; COMPOSE REQUIRE on a suspended
    // inherited-ALL handle also survives reuse.
    let mut req_h = 0x304u32;
    server
        .import_resource(&owner, root, 0x100, &mut req_h, 0x2, 0x2, false)
        .unwrap();
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree(root, req_h);
    assert_eq!(
        server.share_resource(
            &owner,
            root,
            req_h,
            b,
            3,
            crate::rmapi::client::SHARE_ACTION_REQUIRE as u16,
            ACCESS_DUP_OBJECT
        ),
        status::OK
    );
    assert_eq!(
        server.share_resource(
            &owner,
            root,
            req_h,
            0,
            1,
            crate::rmapi::client::SHARE_ACTION_COMPOSE as u16,
            ACCESS_DUP_OBJECT
        ),
        status::OK
    );
    server.clear_share_suspended(root, req_h);
    server.reset_confirmed_share_policy(root, 0x100, req_h);
    assert!(!server.may_dup_from(&stranger, c, root, req_h));
    assert!(!server.may_dup_from(&stranger, b, root, req_h));

    // A suspended parent with a live child strips grants issued during suspension immediately on
    // confirmed same-parent reuse, so clearing suspension never exposes that grant even while the
    // child keeps the inheritance reset deferred.
    let (mut def_p, mut def_c) = (0x305u32, 0x405u32);
    server
        .import_resource(&owner, root, 0x100, &mut def_p, 0x2, 0x2, false)
        .unwrap();
    server
        .import_resource(&owner, root, def_p, &mut def_c, 0x2, 0x2, false)
        .unwrap();
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree(root, def_p);
    assert_eq!(
        server.share_resource(&owner, root, def_p, c, 3, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    server.reset_confirmed_share_policy(root, 0x100, def_p);
    server.clear_share_suspended(root, def_p);
    assert!(!server.may_dup_from(&stranger, c, root, def_p));
    assert!(server.resource_meta(root, def_c).is_some());
}

#[test]
fn destroy_listed_precomputes_confirmed_subtree_and_preserves_outside_class_links() {
    struct ClassTree {
        parents: Vec<(u32, u32, u32)>,
        destroyed: Vec<u32>,
    }
    impl Objects for ClassTree {
        fn construct(
            &mut self,
            _: &ObjectRef,
            _: &'static ResourceDescriptor,
            _: &mut [u8],
            _: &Scope,
        ) -> NvStatus {
            status::OK
        }
        fn destruct(&mut self, object: &ObjectRef) {
            self.destroyed.push(object.handle);
            self.parents
                .retain(|&(c, h, _)| !(c == object.client && h == object.handle));
        }
        fn control(
            &mut self,
            _: &Caller,
            _: &ObjectRef,
            _: &ControlMethod,
            _: &mut [u8],
        ) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn class_parent(&self, client: u32, handle: u32) -> Option<u32> {
            self.parents
                .iter()
                .find(|&&(c, h, _)| c == client && h == handle)
                .map(|&(_, _, p)| p)
        }
    }

    let (mut server, _, owner, root, _b, _c, _stranger) = share_fixture();
    // Case 1: `sib_q` (0x201) and `child_h` (0x202) share native parent `0x100`, while
    // `child_h`'s confirmed parent is `sib_q` (inside `0x100`'s confirmed subtree).
    // Free order visits `sib_q` before `child_h`; precomputation must still clear `child_h`.
    let (mut sib_q, mut child_h) = (0x201u32, 0x202u32);
    server
        .import_resource(&owner, root, 0x100, &mut sib_q, 0x2, 0x2, false)
        .unwrap();
    server
        .import_resource(&owner, root, 0x100, &mut child_h, 0x2, 0x2, false)
        .unwrap();
    let mut tree = ClassTree {
        parents: std::vec![
            (root, 0x100, root),
            (root, sib_q, 0x100),
            (root, child_h, sib_q),
        ],
        destroyed: Vec::new(),
    };
    server.reset_confirmed_share_policy_with(root, sib_q, child_h, |c, h| tree.class_parent(c, h));
    assert!(server.reserve_share_suspended(2));
    server.suspend_share_policy_subtree_with(root, sib_q, |c, h| tree.class_parent(c, h));
    server.suspend_share_policy_subtree_with(root, child_h, |c, h| tree.class_parent(c, h));
    assert!(server.free_object(root, 0x100, &mut tree));
    assert!(!server.is_share_suspended(root, sib_q));
    assert!(!server.is_share_suspended(root, child_h));
    assert!(tree.destroyed.contains(&sib_q));
    assert!(tree.destroyed.contains(&child_h));

    // Case 2: `outside_h` (0x302) has obsolete native parent `dev_old` (0x102), but its
    // confirmed parent is suspended `dev_ext` (0x103) and `outside_h` has NO direct
    // suspension record. Freeing `dev_old` must skip `destruct(outside_h)` so its
    // GpuClasses link to `dev_ext` stays intact and `is_share_chain_suspended_with` stays true.
    let (mut dev_old, mut dev_ext, mut outside_h) = (0x102u32, 0x103u32, 0x302u32);
    server
        .import_resource(&owner, root, root, &mut dev_old, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, root, &mut dev_ext, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, dev_old, &mut outside_h, 0x2, 0x2, false)
        .unwrap();
    tree.parents.push((root, dev_old, root));
    tree.parents.push((root, dev_ext, root));
    tree.parents.push((root, outside_h, dev_ext));
    tree.destroyed.clear();
    server.reset_confirmed_share_policy_with(root, dev_ext, outside_h, |c, h| {
        tree.class_parent(c, h)
    });
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree_with(root, dev_ext, |c, h| tree.class_parent(c, h));
    assert!(!server.is_share_suspended(root, outside_h));
    assert!(server.free_object(root, dev_old, &mut tree));
    assert!(!tree.destroyed.contains(&outside_h));
    assert_eq!(tree.class_parent(root, outside_h), Some(dev_ext));
    assert!(server.resource_meta(root, outside_h).is_some());
    assert!(server.is_share_chain_suspended_with(root, outside_h, |c, h| tree.class_parent(c, h)));
    // Subsequent confirmed free of `dev_ext` still finds the retained Server mirror and runs its
    // destructor.
    assert!(server.free_object(root, dev_ext, &mut tree));
    assert!(tree.destroyed.contains(&outside_h));

    // Case 3: Client policy grants ALL duplication rights while `surviving_h` (0x303) has
    // obsolete native parent `old_p` (0x104) and confirmed parent `live_q` (0x105), unsuspended.
    // Freeing `old_p` must preserve `surviving_h`'s fail-closed policy (and Server mirror), so a
    // non-owner caller stays denied until `live_q` frees it and runs its destructor.
    assert_eq!(
        server.share_resource(&owner, root, root, 0, 1, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    let (mut old_p, mut live_q, mut surviving_h) = (0x104u32, 0x105u32, 0x303u32);
    server
        .import_resource(&owner, root, root, &mut old_p, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, root, &mut live_q, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, old_p, &mut surviving_h, 0x2, 0x2, false)
        .unwrap();
    tree.parents.push((root, old_p, root));
    tree.parents.push((root, live_q, root));
    tree.parents.push((root, surviving_h, live_q));
    tree.destroyed.clear();
    server.reset_confirmed_share_policy_with(root, live_q, surviving_h, |c, h| {
        tree.class_parent(c, h)
    });
    assert_eq!(
        server.may_share(&_stranger, root, surviving_h),
        Err(status::INSUFFICIENT_PERMISSIONS)
    );
    assert!(server.free_object(root, old_p, &mut tree));
    assert!(!tree.destroyed.contains(&surviving_h));
    assert_eq!(tree.class_parent(root, surviving_h), Some(live_q));
    assert!(server.resource_meta(root, surviving_h).is_some());
    assert_eq!(
        server.may_share(&_stranger, root, surviving_h),
        Err(status::INSUFFICIENT_PERMISSIONS)
    );
    assert!(server.free_object(root, live_q, &mut tree));
    assert!(tree.destroyed.contains(&surviving_h));

    // Case 4: Native chain `chain_p -> chain_h -> chain_c` where `chain_h` confirmed under `dst_q`
    // and `chain_c` confirmed under `dst_r`. Freeing `chain_p` must reparent `chain_c` to `dst_r`
    // rather than leaving it attached to retained `chain_h`, so `free_object(dst_r)` frees it.
    let (mut chain_p, mut chain_h, mut chain_c, mut dst_q, mut dst_r) =
        (0x106u32, 0x206u32, 0x306u32, 0x107u32, 0x108u32);
    for (h, p, cls) in [
        (&mut chain_p, root, 0x80u32),
        (&mut dst_q, root, 0x80),
        (&mut dst_r, root, 0x80),
        (&mut chain_h, 0x106, 0x2),
        (&mut chain_c, 0x206, 0x2),
    ] {
        let ic = if cls == 0x80 { 0xe0ac20 } else { cls };
        server
            .import_resource(&owner, root, p, h, cls, ic, false)
            .unwrap();
    }
    tree.parents.extend([
        (root, chain_p, root),
        (root, dst_q, root),
        (root, dst_r, root),
        (root, chain_h, dst_q),
        (root, chain_c, dst_r),
    ]);
    tree.destroyed.clear();
    server.reset_confirmed_share_policy_with(root, dst_q, chain_h, |c, h| tree.class_parent(c, h));
    server.reset_confirmed_share_policy_with(root, dst_r, chain_c, |c, h| tree.class_parent(c, h));
    assert!(server.free_object(root, chain_p, &mut tree));
    assert!(!tree.destroyed.contains(&chain_h));
    assert!(!tree.destroyed.contains(&chain_c));
    assert!(server.free_object(root, dst_r, &mut tree));
    assert!(tree.destroyed.contains(&chain_c));
    assert!(server.resource_meta(root, chain_c).is_none());
    assert!(server.free_object(root, dst_q, &mut tree));
    assert!(tree.destroyed.contains(&chain_h));

    // Case 5: Retained child whose confirmed parent `class_only_p` has no Server mirror is freed
    // when `free_direct_children` runs for `class_only_p`, while a child confirmed under `moved_r`
    // is detached instead of destroyed.
    let (mut old_dev, mut retained_child, mut moved_child, mut moved_r) =
        (0x109u32, 0x309u32, 0x30au32, 0x10au32);
    let class_only_p = 0x10bu32;
    server
        .import_resource(&owner, root, root, &mut old_dev, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, root, &mut moved_r, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, old_dev, &mut retained_child, 0x2, 0x2, false)
        .unwrap();
    server
        .import_resource(&owner, root, old_dev, &mut moved_child, 0x2, 0x2, false)
        .unwrap();
    tree.parents.extend([
        (root, old_dev, root),
        (root, moved_r, root),
        (root, class_only_p, root),
        (root, retained_child, class_only_p),
        (root, moved_child, class_only_p),
    ]);
    tree.destroyed.clear();
    server.reset_confirmed_share_policy_with(root, class_only_p, retained_child, |c, h| {
        tree.class_parent(c, h)
    });
    server.reset_confirmed_share_policy_with(root, class_only_p, moved_child, |c, h| {
        tree.class_parent(c, h)
    });
    assert!(server.free_object(root, old_dev, &mut tree));
    assert!(server.resource_meta(root, class_only_p).is_none());
    assert!(server.resource_meta(root, retained_child).is_some());
    assert!(server.resource_meta(root, moved_child).is_some());
    // `moved_child` later moves under `moved_r` before `class_only_p` is confirmed freed.
    tree.parents
        .retain(|&(c, h, _)| !(c == root && h == moved_child));
    tree.parents.push((root, moved_child, moved_r));
    server.free_direct_children(root, class_only_p, &mut tree);
    assert!(tree.destroyed.contains(&retained_child));
    assert!(server.resource_meta(root, retained_child).is_none());
    assert!(!tree.destroyed.contains(&moved_child));
    assert!(server.resource_meta(root, moved_child).is_some());
    assert!(server.free_object(root, moved_r, &mut tree));
    assert!(tree.destroyed.contains(&moved_child));

    // Case 6: `d6 -> p6 -> h6 -> c6` where `p6` moves under `q6`, `c6` moves under `r6`, and `h6`
    // stays under `p6` with a suspended-then-cleared policy whose same-parent reset is pending on
    // `c6`. Detaching `c6` during `free_object(d6)` must finish `h6`'s pending reset so `h6`
    // inherits `p6`'s explicit grant.
    let (mut d6, mut q6, mut r6, mut p6, mut h6, mut c6) =
        (0x10cu32, 0x10du32, 0x10eu32, 0x20cu32, 0x30cu32, 0x40cu32);
    for (h, p, cls) in [
        (&mut d6, root, 0x80u32),
        (&mut q6, root, 0x80),
        (&mut r6, root, 0x80),
        (&mut p6, 0x10c, 0x2),
        (&mut h6, 0x20c, 0x2),
        (&mut c6, 0x30c, 0x2),
    ] {
        let ic = if cls == 0x80 { 0xe0ac20 } else { cls };
        server
            .import_resource(&owner, root, p, h, cls, ic, false)
            .unwrap();
    }
    tree.parents.extend([
        (root, d6, root),
        (root, q6, root),
        (root, r6, root),
        (root, p6, q6),
        (root, h6, p6),
        (root, c6, r6),
    ]);
    assert_eq!(
        server.share_resource(&owner, root, p6, 0, 1, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    server.reset_confirmed_share_policy_with(root, q6, p6, |c, h| tree.class_parent(c, h));
    assert_eq!(
        server.share_resource_with(&owner, root, p6, 0, 1, 0, ACCESS_DUP_OBJECT, |c, h| {
            tree.class_parent(c, h)
        }),
        status::OK
    );
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree_with(root, h6, |c, h| tree.class_parent(c, h));
    server.clear_share_suspended_with(root, h6, |c, h| tree.class_parent(c, h));
    // Re-queue pending reset on `h6` while `c6` is still attached and `h6` is unsuspended.
    server.reset_confirmed_share_policy_with(root, p6, h6, |c, h| tree.class_parent(c, h));
    assert!(
        !server.may_dup_from_device_with_parent(&_stranger, 0, root, h6, false, |c, h| tree
            .class_parent(c, h))
    );
    assert!(server.free_object(root, d6, &mut tree));
    assert!(
        server.may_dup_from_device_with_parent(&_stranger, 0, root, h6, false, |c, h| tree
            .class_parent(c, h))
    );
    assert!(server.free_object(root, r6, &mut tree));
    assert!(server.free_object(root, q6, &mut tree));

    // Case 7: Non-diverged retained child `nd_child` whose `GpuClasses` entry is absent keeps
    // its surviving retained `Server` parent `nd_parent` instead of getting detached to `0`.
    let (mut nd_d, mut nd_q, mut nd_parent, mut nd_child) =
        (0x110u32, 0x111u32, 0x210u32, 0x310u32);
    for (h, p, cls) in [
        (&mut nd_d, root, 0x80u32),
        (&mut nd_q, root, 0x80),
        (&mut nd_parent, 0x110, 0x2),
        (&mut nd_child, 0x210, 0x2),
    ] {
        let ic = if cls == 0x80 { 0xe0ac20 } else { cls };
        server
            .import_resource(&owner, root, p, h, cls, ic, false)
            .unwrap();
    }
    tree.parents.extend([
        (root, nd_d, root),
        (root, nd_q, root),
        (root, nd_parent, nd_q),
    ]);
    server.reset_confirmed_share_policy_with(root, nd_q, nd_parent, |c, h| tree.class_parent(c, h));
    assert!(server.free_object(root, nd_d, &mut tree));
    assert_eq!(server.object(root, nd_child).unwrap().parent, nd_parent);
    assert!(server.free_object(root, nd_q, &mut tree));
    assert!(server.resource_meta(root, nd_child).is_none());

    // Case 8: Retaining `ri_child` under class-only parent `ri_parent` and later importing
    // `ri_parent` via `import_resource` initializes `ri_parent.child_count`, so
    // `free_object(ri_parent)` cascades to `ri_child`.
    let (mut ri_old, mut ri_child) = (0x112u32, 0x312u32);
    let mut ri_parent = 0x113u32;
    server
        .import_resource(&owner, root, root, &mut ri_old, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, ri_old, &mut ri_child, 0x2, 0x2, false)
        .unwrap();
    tree.parents.extend([
        (root, ri_old, root),
        (root, ri_parent, root),
        (root, ri_child, ri_parent),
    ]);
    tree.destroyed.clear();
    server.reset_confirmed_share_policy_with(root, ri_parent, ri_child, |c, h| {
        tree.class_parent(c, h)
    });
    assert!(server.free_object(root, ri_old, &mut tree));
    assert!(server.resource_meta(root, ri_parent).is_none());
    assert_eq!(server.object(root, ri_child).unwrap().parent, ri_parent);
    server
        .import_resource(&owner, root, root, &mut ri_parent, 0x80, 0xe0ac20, false)
        .unwrap();
    assert!(server.free_object(root, ri_parent, &mut tree));
    assert!(server.resource_meta(root, ri_child).is_none());
    assert!(tree.destroyed.contains(&ri_child));

    // Case 9: `mv9` retains native parent `old_p9` while its confirmed parent moved to class-only
    // `cls_q9`. Freeing `cls_q9` before `old_p9` via `free_direct_children` still selects and
    // destroys `mv9` using confirmed parentage.
    let (mut old_p9, mut mv9) = (0x114u32, 0x314u32);
    let cls_q9 = 0x115u32;
    server
        .import_resource(&owner, root, root, &mut old_p9, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, old_p9, &mut mv9, 0x2, 0x2, false)
        .unwrap();
    tree.parents.extend([
        (root, old_p9, root),
        (root, cls_q9, root),
        (root, mv9, cls_q9),
    ]);
    tree.destroyed.clear();
    server.reset_confirmed_share_policy_with(root, cls_q9, mv9, |c, h| tree.class_parent(c, h));
    assert_eq!(server.object(root, mv9).unwrap().parent, old_p9);
    server.free_direct_children(root, cls_q9, &mut tree);
    assert!(server.resource_meta(root, mv9).is_none());
    assert!(tree.destroyed.contains(&mv9));
    assert!(server.resource_meta(root, old_p9).is_some());

    // Case 10: `h10` retains native parent `p10` while its confirmed parent moved to mirrored
    // `q10`, and `c10` is a child of `h10`. Freeing `q10` before `p10` must include `h10` and
    // `c10` via effective parentage and destroy each exactly once.
    let (mut p10, mut q10, mut h10, mut c10) = (0x116u32, 0x117u32, 0x316u32, 0x416u32);
    for (h, p, cls) in [
        (&mut p10, root, 0x80u32),
        (&mut q10, root, 0x80),
        (&mut h10, 0x116, 0x2),
        (&mut c10, 0x316, 0x2),
    ] {
        let ic = if cls == 0x80 { 0xe0ac20 } else { cls };
        server
            .import_resource(&owner, root, p, h, cls, ic, false)
            .unwrap();
    }
    tree.parents
        .extend([(root, p10, root), (root, q10, root), (root, h10, q10)]);
    server.reset_confirmed_share_policy_with(root, q10, h10, |c, h| tree.class_parent(c, h));
    assert_eq!(server.object(root, h10).unwrap().parent, p10);
    tree.destroyed.clear();
    assert!(server.free_object(root, q10, &mut tree));
    assert!(server.resource_meta(root, q10).is_none());
    assert!(server.resource_meta(root, h10).is_none());
    assert!(server.resource_meta(root, c10).is_none());
    assert_eq!(tree.destroyed.iter().filter(|&&h| h == h10).count(), 1);
    assert_eq!(tree.destroyed.iter().filter(|&&h| h == c10).count(), 1);
    assert!(server.resource_meta(root, p10).is_some());
    assert!(server.free_object(root, p10, &mut tree));
    assert_eq!(tree.destroyed.iter().filter(|&&h| h == h10).count(), 1);

    // Case 11: A plain grant issued on a confirmed-replaced resource while an ancestor is
    // suspended preserves `pending_policy_reset`, so unsuspension still strips that grant.
    let (mut anc11, mut leaf11) = (0x118u32, 0x218u32);
    server
        .import_resource(&owner, root, root, &mut anc11, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, anc11, &mut leaf11, 0x2, 0x2, false)
        .unwrap();
    tree.parents
        .extend([(root, anc11, root), (root, leaf11, anc11)]);
    assert_eq!(
        server.share_resource(&owner, root, leaf11, 0, 1, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree_with(root, anc11, |c, h| tree.class_parent(c, h));
    server.reset_confirmed_share_policy_with(root, anc11, leaf11, |c, h| tree.class_parent(c, h));
    assert_eq!(
        server.share_resource_with(&owner, root, leaf11, 0, 1, 0, ACCESS_DUP_OBJECT, |c, h| {
            tree.class_parent(c, h)
        }),
        status::OK
    );
    // A subsequent COMPOSE REQUIRE on an unrelated right while still suspended must also keep
    // `pending_policy_reset`, so unsuspension still strips the earlier ACCESS_DUP_OBJECT grant.
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            leaf11,
            0,
            1,
            u16::from(crate::rmapi::client::SHARE_ACTION_COMPOSE)
                | u16::from(crate::rmapi::client::SHARE_ACTION_REQUIRE),
            ACCESS_DEBUG,
            |c, h| tree.class_parent(c, h)
        ),
        status::OK
    );
    assert!(!server
        .may_dup_from_device_with_parent(&_stranger, 0, root, leaf11, false, |c, h| tree
            .class_parent(c, h)));
    server.clear_share_suspended_with(root, anc11, |c, h| tree.class_parent(c, h));
    assert!(!server
        .may_dup_from_device_with_parent(&_stranger, 0, root, leaf11, false, |c, h| tree
            .class_parent(c, h)));

    // Case 12: Confirmed ancestry `q12 -> u12 (class-only) -> h12` where `h12` has native parent
    // `p12` outside `q12`. Freeing `q12` must discover and destroy `h12` across `u12`.
    let (mut p12, mut q12, mut h12) = (0x119u32, 0x11au32, 0x319u32);
    let u12 = 0x21au32;
    for (h, p, cls) in [
        (&mut p12, root, 0x80u32),
        (&mut q12, root, 0x80),
        (&mut h12, 0x119, 0x2),
    ] {
        let ic = if cls == 0x80 { 0xe0ac20 } else { cls };
        server
            .import_resource(&owner, root, p, h, cls, ic, false)
            .unwrap();
    }
    tree.parents.extend([
        (root, p12, root),
        (root, q12, root),
        (root, u12, q12),
        (root, h12, u12),
    ]);
    server.reset_confirmed_share_policy_with(root, u12, h12, |c, h| tree.class_parent(c, h));
    tree.destroyed.clear();
    assert!(server.free_object(root, q12, &mut tree));
    assert!(server.resource_meta(root, q12).is_none());
    assert!(server.resource_meta(root, h12).is_none());
    assert_eq!(tree.destroyed.iter().filter(|&&h| h == h12).count(), 1);
    assert!(server.resource_meta(root, p12).is_some());

    // Case 13: Native chain `root -> a13 -> b13 -> c13` and confirmed chain
    // `root -> c13 -> u13 (class-only) -> a13 -> b13` form a cycle when combined.
    // Freeing `a13` must not re-enter `a13` through `c13`: `b13` is destroyed before `a13`
    // and `c13` is retained.
    let (mut a13, mut b13, mut c13) = (0x11bu32, 0x21bu32, 0x31bu32);
    let u13 = 0x41bu32;
    for (h, p, cls) in [
        (&mut a13, root, 0x80u32),
        (&mut b13, 0x11b, 0x2),
        (&mut c13, 0x21b, 0x2),
    ] {
        let ic = if cls == 0x80 { 0xe0ac20 } else { cls };
        server
            .import_resource(&owner, root, p, h, cls, ic, false)
            .unwrap();
    }
    tree.parents.extend([
        (root, c13, root),
        (root, u13, c13),
        (root, a13, u13),
        (root, b13, a13),
    ]);
    server.reset_confirmed_share_policy_with(root, root, c13, |c, h| tree.class_parent(c, h));
    server.reset_confirmed_share_policy_with(root, u13, a13, |c, h| tree.class_parent(c, h));
    tree.destroyed.clear();
    assert!(server.free_object(root, a13, &mut tree));
    let pos_b = tree.destroyed.iter().position(|&h| h == b13).unwrap();
    let pos_a = tree.destroyed.iter().position(|&h| h == a13).unwrap();
    assert!(
        pos_b < pos_a,
        "expected b13 before a13, got {:?}",
        tree.destroyed
    );
    assert!(server.resource_meta(root, c13).is_some());

    // Case 14: Equal `internal_class` with handles `a14 < b14 < c14`, native ancestry
    // `root -> a14 -> c14 -> b14`, and confirmed ancestry `root -> a14 -> b14 -> c14`.
    // Later sibling revisit `c14 -> b14` must not reverse confirmed order (`c14` before `b14`).
    let (mut a14, mut b14, mut c14) = (0x501u32, 0x502u32, 0x503u32);
    for (h, p) in [(&mut a14, root), (&mut c14, 0x501), (&mut b14, 0x503)] {
        server
            .import_resource(&owner, root, p, h, 0x2, 0x2, false)
            .unwrap();
    }
    tree.parents
        .extend([(root, a14, root), (root, b14, a14), (root, c14, b14)]);
    server.reset_confirmed_share_policy_with(root, a14, b14, |c, h| tree.class_parent(c, h));
    server.reset_confirmed_share_policy_with(root, b14, c14, |c, h| tree.class_parent(c, h));
    tree.destroyed.clear();
    assert!(server.free_object(root, a14, &mut tree));
    let pos_c14 = tree.destroyed.iter().position(|&h| h == c14).unwrap();
    let pos_b14 = tree.destroyed.iter().position(|&h| h == b14).unwrap();
    let pos_a14 = tree.destroyed.iter().position(|&h| h == a14).unwrap();
    assert!(
        pos_c14 < pos_b14 && pos_b14 < pos_a14,
        "expected c14 < b14 < a14, got {:?}",
        tree.destroyed
    );

    // Case 15: Confirmed replacement under a suspended ancestor while a live child remains:
    // clearing suspension must strip a transient grant issued during suspension immediately,
    // even though `child_count != 0` keeps full inheritance reset deferred.
    let (mut anc15, mut res15, mut ch15) = (0x511u32, 0x512u32, 0x513u32);
    for (h, p, cls) in [
        (&mut anc15, root, 0x80u32),
        (&mut res15, 0x511, 0x2),
        (&mut ch15, 0x512, 0x2),
    ] {
        let ic = if cls == 0x80 { 0xe0ac20 } else { cls };
        server
            .import_resource(&owner, root, p, h, cls, ic, false)
            .unwrap();
    }
    tree.parents.extend([
        (root, anc15, root),
        (root, res15, anc15),
        (root, ch15, res15),
    ]);
    assert_eq!(
        server.share_resource(&owner, root, res15, 0, 1, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree_with(root, anc15, |c, h| tree.class_parent(c, h));
    server.reset_confirmed_share_policy_with(root, anc15, res15, |c, h| tree.class_parent(c, h));
    assert_eq!(
        server.share_resource_with(&owner, root, res15, 0, 1, 0, ACCESS_DUP_OBJECT, |c, h| {
            tree.class_parent(c, h)
        }),
        status::OK
    );
    server.clear_share_suspended_with(root, anc15, |c, h| tree.class_parent(c, h));
    assert!(server.resource_meta(root, ch15).is_some());
    assert!(!server
        .may_dup_from_device_with_parent(&_stranger, 0, root, res15, false, |c, h| tree
            .class_parent(c, h)));

    // Case 16: Two consecutive class-only ancestors `p16 -> u16 -> h16` where `h16` retains
    // native parent `old_p16` outside `p16`. `free_direct_children(root, p16, ...)` must
    // discover and destroy `h16` while leaving `old_p16` intact.
    let (mut old_p16, mut h16) = (0x521u32, 0x522u32);
    let (p16, u16_h) = (0x523u32, 0x524u32);
    server
        .import_resource(&owner, root, root, &mut old_p16, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, old_p16, &mut h16, 0x2, 0x2, false)
        .unwrap();
    tree.parents.extend([
        (root, old_p16, root),
        (root, p16, root),
        (root, u16_h, p16),
        (root, h16, u16_h),
    ]);
    server.reset_confirmed_share_policy_with(root, u16_h, h16, |c, h| tree.class_parent(c, h));
    tree.destroyed.clear();
    server.free_direct_children(root, p16, &mut tree);
    assert!(server.resource_meta(root, h16).is_none());
    assert_eq!(tree.destroyed.iter().filter(|&&h| h == h16).count(), 1);
    assert!(server.resource_meta(root, old_p16).is_some());

    // Case 17: Diverged (reparented) resource confirmed under a suspended ancestor:
    // an intervening grant issued while that ancestor remains suspended must be stripped
    // when the ancestor unsuspends.
    let (mut old_anc17, mut new_anc17, mut res17) = (0x531u32, 0x532u32, 0x533u32);
    for (h, p, cls) in [
        (&mut old_anc17, root, 0x80u32),
        (&mut new_anc17, root, 0x80u32),
        (&mut res17, 0x531, 0x2),
    ] {
        let ic = if cls == 0x80 { 0xe0ac20 } else { cls };
        server
            .import_resource(&owner, root, p, h, cls, ic, false)
            .unwrap();
    }
    tree.parents.extend([
        (root, old_anc17, root),
        (root, new_anc17, root),
        (root, res17, new_anc17),
    ]);
    assert_eq!(
        server.share_resource(&owner, root, res17, 0, 1, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree_with(root, new_anc17, |c, h| tree.class_parent(c, h));
    server
        .reset_confirmed_share_policy_with(root, new_anc17, res17, |c, h| tree.class_parent(c, h));
    assert!(!server
        .may_dup_from_device_with_parent(&_stranger, 0, root, res17, false, |c, h| tree
            .class_parent(c, h)));
    assert_eq!(
        server.share_resource_with(&owner, root, res17, 0, 1, 0, ACCESS_DUP_OBJECT, |c, h| {
            tree.class_parent(c, h)
        }),
        status::OK
    );
    server.clear_share_suspended_with(root, new_anc17, |c, h| tree.class_parent(c, h));
    assert!(!server
        .may_dup_from_device_with_parent(&_stranger, 0, root, res17, false, |c, h| tree
            .class_parent(c, h)));

    // Case 17b: Diverged resource confirmed under a suspended ancestor where the owner replaces
    // the policy with a non-COMPOSE REQUIRE (then composes a grant while still suspended).
    // Clearing suspension must strip the transient grant while preserving the replacement's
    // completeness and explicit REQUIRE so a subsequent COMPOSE succeeds.
    let mut res17b = 0x534u32;
    server
        .import_resource(&owner, root, old_anc17, &mut res17b, 0x2, 0x2, false)
        .unwrap();
    tree.parents.push((root, res17b, new_anc17));
    assert_eq!(
        server.share_resource(&owner, root, res17b, 0, 1, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    server.suspend_share_policy_subtree_with(root, new_anc17, |c, h| tree.class_parent(c, h));
    server
        .reset_confirmed_share_policy_with(root, new_anc17, res17b, |c, h| tree.class_parent(c, h));
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            res17b,
            root,
            3,
            u16::from(crate::rmapi::client::SHARE_ACTION_REQUIRE),
            ACCESS_DUP_OBJECT,
            |c, h| tree.class_parent(c, h),
        ),
        status::OK
    );
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            res17b,
            0,
            1,
            u16::from(crate::rmapi::client::SHARE_ACTION_COMPOSE),
            ACCESS_DUP_OBJECT,
            |c, h| tree.class_parent(c, h),
        ),
        status::OK
    );
    server.clear_share_suspended_with(root, new_anc17, |c, h| tree.class_parent(c, h));
    assert!(!server.may_dup_from_device_with_parent(
        &_stranger,
        root,
        root,
        res17b,
        false,
        |c, h| tree.class_parent(c, h)
    ));
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            res17b,
            0,
            1,
            u16::from(crate::rmapi::client::SHARE_ACTION_COMPOSE),
            ACCESS_DUP_OBJECT,
            |c, h| tree.class_parent(c, h),
        ),
        status::OK
    );
    assert!(server.may_dup_from_device_with_parent(
        &_stranger,
        root,
        root,
        res17b,
        false,
        |c, h| tree.class_parent(c, h)
    ));
    assert!(!server
        .may_dup_from_device_with_parent(&_stranger, 0, root, res17b, false, |c, h| tree
            .class_parent(c, h)));

    // Case 19: Explicit REVOKE during suspension followed by a second ambiguous free before
    // confirmed same-parent reuse must preserve `explicit_share_policy` so client-wide grants
    // are not re-enabled after reuse.
    let mut res19 = 0x551u32;
    server
        .import_resource(&owner, root, root, &mut res19, 0x2, 0x2, false)
        .unwrap();
    tree.parents.push((root, res19, root));
    assert_eq!(
        server.share_resource(&owner, root, root, 0, 1, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert!(server.reserve_share_suspended(2));
    server.suspend_share_policy_subtree_with(root, res19, |c, h| tree.class_parent(c, h));
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            res19,
            0,
            1,
            u16::from(crate::rmapi::client::SHARE_ACTION_REVOKE),
            ACCESS_DUP_OBJECT,
            |c, h| tree.class_parent(c, h),
        ),
        status::OK
    );
    server.suspend_share_policy_subtree_with(root, res19, |c, h| tree.class_parent(c, h));
    server.clear_share_suspended_with(root, res19, |c, h| tree.class_parent(c, h));
    server.reset_confirmed_share_policy_with(root, root, res19, |c, h| tree.class_parent(c, h));
    assert!(!server
        .may_dup_from_device_with_parent(&_stranger, 0, root, res19, false, |c, h| tree
            .class_parent(c, h)));

    // Case 20: Unmodified child created/confirmed under an already-suspended parent must record
    // `pending_policy_reset` so an explicit grant issued during suspension is stripped when
    // the parent unsuspends.
    let (mut anc20, mut ch20) = (0x561u32, 0x562u32);
    server
        .import_resource(&owner, root, root, &mut anc20, 0x80, 0xe0ac20, false)
        .unwrap();
    tree.parents.push((root, anc20, root));
    server.suspend_share_policy_subtree_with(root, anc20, |c, h| tree.class_parent(c, h));
    server
        .import_resource(&owner, root, anc20, &mut ch20, 0x2, 0x2, false)
        .unwrap();
    tree.parents.push((root, ch20, anc20));
    server.reset_confirmed_share_policy_with(root, anc20, ch20, |c, h| tree.class_parent(c, h));
    assert_eq!(
        server.share_resource_with(&owner, root, ch20, 0, 1, 0, ACCESS_DUP_OBJECT, |c, h| {
            tree.class_parent(c, h)
        }),
        status::OK
    );
    server.clear_share_suspended_with(root, anc20, |c, h| tree.class_parent(c, h));
    assert!(
        !server.may_dup_from_device_with_parent(&_stranger, 0, root, ch20, false, |c, h| tree
            .class_parent(c, h))
    );

    // Case 23: Ancestor-only suspension followed by explicit REQUIRE on a child, a first direct
    // ambiguous free of that child, same-parent reuse, and restoring the ancestor grant must
    // preserve the REQUIRE restriction and keep unauthorized duplication denied.
    let (mut anc23, mut ch23) = (0x581u32, 0x582u32);
    for (h, p, cls) in [(&mut anc23, root, 0x80u32), (&mut ch23, 0x581, 0x2)] {
        let ic = if cls == 0x80 { 0xe0ac20 } else { cls };
        server
            .import_resource(&owner, root, p, h, cls, ic, false)
            .unwrap();
    }
    tree.parents
        .extend([(root, anc23, root), (root, ch23, anc23)]);
    assert!(server.reserve_share_suspended(2));
    server.suspend_share_policy_subtree_with(root, anc23, |c, h| tree.class_parent(c, h));
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            ch23,
            root,
            3,
            u16::from(crate::rmapi::client::SHARE_ACTION_REQUIRE),
            ACCESS_DUP_OBJECT,
            |c, h| tree.class_parent(c, h),
        ),
        status::OK
    );
    server.suspend_share_policy_subtree_with(root, ch23, |c, h| tree.class_parent(c, h));
    server.clear_share_suspended_with(root, ch23, |c, h| tree.class_parent(c, h));
    server.clear_share_suspended_with(root, anc23, |c, h| tree.class_parent(c, h));
    server.reset_confirmed_share_policy_with(root, anc23, ch23, |c, h| tree.class_parent(c, h));
    assert_eq!(
        server.share_resource_with(&owner, root, anc23, 0, 1, 0, ACCESS_DUP_OBJECT, |c, h| {
            tree.class_parent(c, h)
        }),
        status::OK
    );
    assert!(
        !server.may_dup_from_device_with_parent(&_stranger, 0, root, ch23, false, |c, h| tree
            .class_parent(c, h))
    );

    // Case 21: (a) An unmirrored intermediate parent missing from both Server and GpuClasses
    // must fail closed in `is_share_chain_suspended_with`. (b) Ambiguously freeing an unrelated
    // handle with `parent_of = None` must not suspend or wipe grants on a diverged resource.
    let (child_under_missing, missing_mid) = (0x570u32, 0x571u32);
    tree.parents.push((root, child_under_missing, missing_mid));
    assert!(
        server.is_share_chain_suspended_with(root, child_under_missing, |c, h| {
            tree.class_parent(c, h)
        })
    );
    let (mut old21, mut new21, mut un21, mut div21) = (0x572u32, 0x573u32, 0x574u32, 0x575u32);
    for (h, p, cls) in [
        (&mut old21, root, 0x80u32),
        (&mut new21, root, 0x80),
        (&mut un21, root, 0x80),
        (&mut div21, 0x572, 0x2),
    ] {
        let ic = if cls == 0x80 { 0xe0ac20 } else { cls };
        server
            .import_resource(&owner, root, p, h, cls, ic, false)
            .unwrap();
    }
    assert!(server.reserve_share_suspended(1));
    let div21_parent = |c: u32, h: u32| (c == root && h == div21).then_some(new21);
    server.reset_confirmed_share_policy_with(root, new21, div21, div21_parent);
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            div21,
            0,
            1,
            0,
            ACCESS_DUP_OBJECT,
            div21_parent
        ),
        status::OK
    );
    assert!(server.may_dup_from_device_with_parent(
        &_stranger,
        0,
        root,
        div21,
        false,
        div21_parent
    ));
    // Unrelated ambiguous free with `parent_of = None` must not mutate `div21`.
    server.suspend_share_policy_subtree_with(root, un21, |_, _| None);
    assert!(server.may_dup_from_device_with_parent(
        &_stranger,
        0,
        root,
        div21,
        false,
        div21_parent
    ));
    // Case 22: Freeing native parent `old21` when diverged `div21` has no class row destroys
    // `div21` instead of orphaning it with `parent = 0`.
    tree.destroyed.clear();
    assert!(server.free_object(root, old21, &mut tree));
    assert!(server.resource_meta(root, div21).is_none());
    assert_eq!(tree.destroyed.iter().filter(|&&h| h == div21).count(), 1);

    // Case 18: Whole-client teardown with reversed native `root -> a18 -> b18` and confirmed
    // `root -> b18 -> a18` ancestry (with `a18 < b18` and equal `internal_class`). Teardown
    // must follow confirmed parent order and destroy `a18` before `b18`.
    let (mut a18, mut b18) = (0x541u32, 0x542u32);
    server
        .import_resource(&owner, root, root, &mut a18, 0x2, 0x2, false)
        .unwrap();
    server
        .import_resource(&owner, root, a18, &mut b18, 0x2, 0x2, false)
        .unwrap();
    tree.parents.extend([(root, b18, root), (root, a18, b18)]);
    server.reset_confirmed_share_policy_with(root, root, b18, |c, h| tree.class_parent(c, h));
    server.reset_confirmed_share_policy_with(root, b18, a18, |c, h| tree.class_parent(c, h));
    tree.destroyed.clear();
    assert!(server.free_client_by_handle(root, &mut tree));
    let pos_a18 = tree.destroyed.iter().position(|&h| h == a18).unwrap();
    let pos_b18 = tree.destroyed.iter().position(|&h| h == b18).unwrap();
    assert!(
        pos_a18 < pos_b18,
        "expected a18 before b18, got {:?}",
        tree.destroyed
    );
}

#[test]
fn suspend_preserves_pending_reset_and_explicit_policy_and_resolver_fails_closed() {
    #[derive(Default)]
    struct ConfirmedTree {
        parents: std::vec::Vec<(u32, u32, u32)>,
    }
    impl ConfirmedTree {
        fn class_parent(&self, c: u32, h: u32) -> Option<u32> {
            self.parents
                .iter()
                .rev()
                .find(|(cl, obj, _)| *cl == c && *obj == h)
                .map(|&(_, _, p)| p)
        }
    }
    impl Objects for ConfirmedTree {
        fn construct(
            &mut self,
            _: &ObjectRef,
            _: &'static ResourceDescriptor,
            _: &mut [u8],
            _: &Scope,
        ) -> NvStatus {
            status::OK
        }
        fn destruct(&mut self, object: &ObjectRef) {
            self.parents
                .retain(|&(c, h, _)| !(c == object.client && h == object.handle));
        }
        fn control(
            &mut self,
            _: &Caller,
            _: &ObjectRef,
            _: &ControlMethod,
            _: &mut [u8],
        ) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn class_parent(&self, client: u32, handle: u32) -> Option<u32> {
            ConfirmedTree::class_parent(self, client, handle)
        }
    }
    let (mut server, _, owner, root, _b, _c, stranger) = share_fixture();
    let mut tree = ConfirmedTree::default();

    // Case 24: A second ambiguous free on an already-suspended ancestor must preserve a child's
    // `pending_policy_reset` so transient DUP grants issued during suspension are still stripped
    // when the ancestor unsuspends.
    let (mut anc24, mut ch24) = (0x581u32, 0x582u32);
    server
        .import_resource(&owner, root, root, &mut anc24, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, anc24, &mut ch24, 0x2, 0x2, false)
        .unwrap();
    tree.parents
        .extend([(root, anc24, root), (root, ch24, anc24)]);
    assert!(server.reserve_share_suspended(2));
    server.suspend_share_policy_subtree_with(root, anc24, |c, h| tree.class_parent(c, h));
    // Confirm same-parent reuse while `anc24` is suspended to create `pending_policy_reset`.
    server.reset_confirmed_share_policy_with(root, anc24, ch24, |c, h| tree.class_parent(c, h));
    // Suspend the already-suspended ancestor again, then issue a fresh grant during suspension.
    server.suspend_share_policy_subtree_with(root, anc24, |c, h| tree.class_parent(c, h));
    assert_eq!(
        server.share_resource_with(&owner, root, ch24, 0, 1, 0, ACCESS_DUP_OBJECT, |c, h| {
            tree.class_parent(c, h)
        }),
        status::OK
    );
    server.clear_share_suspended_with(root, anc24, |c, h| tree.class_parent(c, h));
    assert!(
        !server.may_dup_from_device_with_parent(&stranger, 0, root, ch24, false, |c, h| tree
            .class_parent(c, h))
    );

    // Case 27: A handle with a retained child reused under an unsuspended parent (`pending_policy_reset`
    // set) must keep that deferred reset across the first ambiguous free of its parent so a grant
    // added during suspension is still stripped after unsuspension and child removal.
    let (mut p27, mut h27, mut gc27) = (0x591u32, 0x592u32, 0x593u32);
    server
        .import_resource(&owner, root, root, &mut p27, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, p27, &mut h27, 0x2, 0x2, false)
        .unwrap();
    server
        .import_resource(&owner, root, h27, &mut gc27, 0x2, 0x2, false)
        .unwrap();
    tree.parents
        .extend([(root, p27, root), (root, h27, p27), (root, gc27, h27)]);
    assert_eq!(
        server.share_resource_with(&owner, root, h27, 0, 1, 0, ACCESS_DUP_OBJECT, |c, h| {
            tree.class_parent(c, h)
        }),
        status::OK
    );
    server.reset_confirmed_share_policy_with(root, p27, h27, |c, h| tree.class_parent(c, h));
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree_with(root, p27, |c, h| tree.class_parent(c, h));
    assert_eq!(
        server.share_resource_with(&owner, root, h27, 0, 1, 0, ACCESS_DUP_OBJECT, |c, h| {
            tree.class_parent(c, h)
        }),
        status::OK
    );
    server.clear_share_suspended_with(root, p27, |c, h| tree.class_parent(c, h));
    assert!(server.free_object(root, gc27, &mut tree));
    assert!(
        !server.may_dup_from_device_with_parent(&stranger, 0, root, h27, false, |c, h| tree
            .class_parent(c, h))
    );

    // Case 25: Pre-suspension REQUIRE/REVOKE restriction must survive an ambiguous free and
    // confirmed same-parent reuse instead of falling back to the wider client-root ALL grant.
    let mut res25 = 0x583u32;
    server
        .import_resource(&owner, root, root, &mut res25, 0x2, 0x2, false)
        .unwrap();
    tree.parents.push((root, res25, root));
    assert_eq!(
        server.share_resource(&owner, root, root, 0, 1, 0, ACCESS_DUP_OBJECT),
        status::OK
    );
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            res25,
            0,
            1,
            u16::from(crate::rmapi::client::SHARE_ACTION_REVOKE),
            ACCESS_DUP_OBJECT,
            |c, h| tree.class_parent(c, h),
        ),
        status::OK
    );
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree_with(root, res25, |c, h| tree.class_parent(c, h));
    server.clear_share_suspended_with(root, res25, |c, h| tree.class_parent(c, h));
    server.reset_confirmed_share_policy_with(root, root, res25, |c, h| tree.class_parent(c, h));
    assert!(
        !server.may_dup_from_device_with_parent(&stranger, 0, root, res25, false, |c, h| tree
            .class_parent(c, h))
    );

    // Case 26: A supplied `parent_of` resolver returning `None` for an unmirrored handle at
    // step 0 must fail closed, while queries without a resolver (`may_dup_from`) still return
    // false once the handle's own suspension record is clear.
    let unmirrored_missing = 0x5c00_9999u32;
    assert!(server.is_share_chain_suspended_with(root, unmirrored_missing, |_, _| None));
    assert!(server.may_dup_from(&stranger, 0, root, unmirrored_missing));
}

#[test]
fn high_priority_free_roots_follow_confirmed_subtree_and_parent() {
    #[derive(Default)]
    struct ConfirmedTree {
        parents: std::vec::Vec<(u32, u32, u32)>,
    }
    impl Objects for ConfirmedTree {
        fn construct(
            &mut self,
            _: &ObjectRef,
            _: &'static ResourceDescriptor,
            _: &mut [u8],
            _: &Scope,
        ) -> NvStatus {
            status::OK
        }
        fn destruct(&mut self, object: &ObjectRef) {
            self.parents
                .retain(|&(c, h, _)| !(c == object.client && h == object.handle));
        }
        fn control(
            &mut self,
            _: &Caller,
            _: &ObjectRef,
            _: &ControlMethod,
            _: &mut [u8],
        ) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn class_parent(&self, client: u32, handle: u32) -> Option<u32> {
            self.parents
                .iter()
                .rev()
                .find(|&&(c, h, _)| c == client && h == handle)
                .map(|&(_, _, p)| p)
        }
    }
    let mut server = std::boxed::Box::new(Server::<4, 64>::new());
    let mut tree = ConfirmedTree::default();
    let root = client(&mut server, &mut tree);
    let q = 0x100u32;
    let dev2 = 0x180u32;
    let p = 0x200u32; // high-priority TSG outside Q
    let h = 0x300u32; // high-priority channel: native parent P, confirmed parent Q
    for (parent, handle, class) in [
        (root, q, 0x0080),
        (root, dev2, 0x0080),
        (dev2, p, 0xa06c),
        (p, h, 0xc36f),
    ] {
        assert_eq!(
            child(&mut server, &mut tree, root, parent, handle, class),
            status::OK
        );
    }
    tree.parents.extend([
        (root, q, root),
        (root, dev2, root),
        (root, p, dev2),
        (root, h, q),
    ]);
    server.reset_confirmed_share_policy_with(root, q, h, |c, obj| tree.class_parent(c, obj));

    // Freeing Q destroys confirmed child H; P is high-priority only on the obsolete native edge,
    // so H must be selected as a root under Q and excluded from P's subtree (where teardown keeps H).
    assert_eq!(
        server
            .high_priority_free_roots(Some(CALLER.owner), root, q, &tree)
            .to_vec(),
        [h]
    );
    assert_eq!(
        server
            .high_priority_free_roots(Some(CALLER.owner), root, p, &tree)
            .to_vec(),
        []
    );
}

#[test]
fn grant_added_to_retained_child_under_suspended_ancestor_is_stripped_on_unsuspend() {
    #[derive(Default)]
    struct ConfirmedTree {
        parents: std::vec::Vec<(u32, u32, u32)>,
    }
    impl ConfirmedTree {
        fn class_parent(&self, c: u32, h: u32) -> Option<u32> {
            self.parents
                .iter()
                .rev()
                .find(|(cl, obj, _)| *cl == c && *obj == h)
                .map(|&(_, _, p)| p)
        }
    }
    impl Objects for ConfirmedTree {
        fn construct(
            &mut self,
            _: &ObjectRef,
            _: &'static ResourceDescriptor,
            _: &mut [u8],
            _: &Scope,
        ) -> NvStatus {
            status::OK
        }
        fn destruct(&mut self, object: &ObjectRef) {
            self.parents
                .retain(|&(c, h, _)| !(c == object.client && h == object.handle));
        }
        fn control(
            &mut self,
            _: &Caller,
            _: &ObjectRef,
            _: &ControlMethod,
            _: &mut [u8],
        ) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn class_parent(&self, client: u32, handle: u32) -> Option<u32> {
            ConfirmedTree::class_parent(self, client, handle)
        }
    }
    let (mut server, _, owner, root, _b, _c, stranger) = share_fixture();
    let mut tree = ConfirmedTree::default();
    let (mut p, mut h, mut h_req) = (0x591u32, 0x592u32, 0x593u32);
    server
        .import_resource(&owner, root, root, &mut p, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, p, &mut h, 0x2, 0x2, false)
        .unwrap();
    server
        .import_resource(&owner, root, p, &mut h_req, 0x2, 0x2, false)
        .unwrap();
    tree.parents
        .extend([(root, p, root), (root, h, p), (root, h_req, p)]);
    // Record an explicit REVOKE on `h_req` before suspension.
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            h_req,
            0,
            1,
            u16::from(crate::rmapi::client::SHARE_ACTION_REVOKE),
            ACCESS_DUP_OBJECT,
            |c, obj| tree.class_parent(c, obj),
        ),
        status::OK
    );
    // Suspend ancestor `p`; neither child has `pending_policy_reset` set yet.
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree_with(root, p, |c, obj| tree.class_parent(c, obj));
    // Add a grant to `h` and a COMPOSE grant to `h_req` while `p` is suspended.
    assert_eq!(
        server.share_resource_with(&owner, root, h, 0, 1, 0, ACCESS_DUP_OBJECT, |c, obj| tree
            .class_parent(c, obj)),
        status::OK
    );
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            h_req,
            0,
            1,
            u16::from(crate::rmapi::client::SHARE_ACTION_COMPOSE),
            ACCESS_DUP_OBJECT,
            |c, obj| tree.class_parent(c, obj),
        ),
        status::OK
    );
    // Clear `p`'s suspension: both transient grants are stripped, and `h_req`'s explicit REVOKE
    // remains intact.
    server.clear_share_suspended_with(root, p, |c, obj| tree.class_parent(c, obj));
    assert!(
        !server.may_dup_from_device_with_parent(&stranger, 0, root, h, false, |c, obj| tree
            .class_parent(c, obj))
    );
    assert!(!server
        .may_dup_from_device_with_parent(&stranger, 0, root, h_req, false, |c, obj| tree
            .class_parent(c, obj)));
}

#[test]
fn stale_strip_grants_marker_is_cleared_by_reset_and_replacement() {
    let (mut server, _, owner, root, _b, _c, stranger) = share_fixture();
    let mut parents: std::vec::Vec<(u32, u32, u32)> = std::vec::Vec::new();
    let lookup = |ps: &[(u32, u32, u32)], c: u32, h: u32| {
        ps.iter()
            .rev()
            .find(|(cl, obj, _)| *cl == c && *obj == h)
            .map(|&(_, _, p)| p)
    };
    let (mut p, mut q, mut h) = (0x5a1u32, 0x5a2u32, 0x5a3u32);
    server
        .import_resource(&owner, root, root, &mut p, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, root, &mut q, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, p, &mut h, 0x2, 0x2, false)
        .unwrap();
    parents.extend([(root, p, root), (root, q, root), (root, h, p)]);
    // Suspend parent `p`, then add a transient grant on `h` (sets `strip_grants_on_unsuspend`).
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree_with(root, p, |c, obj| lookup(&parents, c, obj));
    assert_eq!(
        server.share_resource_with(&owner, root, h, 0, 1, 0, ACCESS_DUP_OBJECT, |c, obj| {
            lookup(&parents, c, obj)
        }),
        status::OK
    );
    assert!(server.strip_grants_on_unsuspend_for_test(root, h));
    // Confirm reuse of `h` under unsuspended parent `q`; clear `h`'s own suspension first
    // (mirroring `on_gsp_object_alloc_confirmed`), then reset strips the transient grant and
    // must consume `strip_grants_on_unsuspend` immediately (even before any non-COMPOSE share).
    parents.push((root, h, q));
    server.clear_share_suspended_with(root, h, |c, obj| lookup(&parents, c, obj));
    assert!(server.strip_grants_on_unsuspend_for_test(root, h));
    server.reset_confirmed_share_policy_with(root, q, h, |c, obj| lookup(&parents, c, obj));
    assert!(!server.strip_grants_on_unsuspend_for_test(root, h));
    assert!(
        !server.may_dup_from_device_with_parent(&stranger, 0, root, h, false, |c, obj| {
            lookup(&parents, c, obj)
        })
    );
    // Install a fresh unsuspended grant on `h` under `q`.
    assert_eq!(
        server.share_resource_with(&owner, root, h, 0, 1, 0, ACCESS_DUP_OBJECT, |c, obj| {
            lookup(&parents, c, obj)
        }),
        status::OK
    );
    assert!(
        server.may_dup_from_device_with_parent(&stranger, 0, root, h, false, |c, obj| {
            lookup(&parents, c, obj)
        })
    );
    // Clearing `p`'s suspension (or an unrelated confirmation retry) must not strip the fresh
    // unsuspended grant.
    server.clear_share_suspended_with(root, p, |c, obj| lookup(&parents, c, obj));
    assert!(
        server.may_dup_from_device_with_parent(&stranger, 0, root, h, false, |c, obj| {
            lookup(&parents, c, obj)
        })
    );
}

#[test]
fn native_fallback_retention_does_not_invalidate_unrelated_confirmed_descendant() {
    #[derive(Default)]
    struct Tree {
        parents: std::vec::Vec<(u32, u32, u32)>,
        destroyed: std::vec::Vec<u32>,
        dep_child: u32,
        dep_on: u32,
    }
    impl Tree {
        fn set_parent(&mut self, c: u32, h: u32, p: u32) {
            self.parents.retain(|&(cl, obj, _)| !(cl == c && obj == h));
            self.parents.push((c, h, p));
        }
    }
    impl Objects for Tree {
        fn construct(
            &mut self,
            _: &ObjectRef,
            _: &'static ResourceDescriptor,
            _: &mut [u8],
            _: &Scope,
        ) -> NvStatus {
            status::OK
        }
        fn destruct(&mut self, object: &ObjectRef) {
            self.destroyed.push(object.handle);
        }
        fn control(
            &mut self,
            _: &Caller,
            _: &ObjectRef,
            _: &ControlMethod,
            _: &mut [u8],
        ) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn class_parent(&self, c: u32, h: u32) -> Option<u32> {
            self.parents
                .iter()
                .find(|(cl, obj, _)| *cl == c && *obj == h)
                .map(|&(_, _, p)| p)
        }
        fn depends_on(&self, object: &ObjectRef, target: &ObjectRef) -> bool {
            object.handle == self.dep_child && target.handle == self.dep_on
        }
    }

    let (mut server, _, owner, root, _, _, _) = share_fixture();
    let mut tree = Tree::default();
    let (mut a, mut x, mut b, mut d) = (0x5b1u32, 0x5b2u32, 0x5b3u32, 0x5b4u32);
    // Native links: root -> A -> X, root -> B, root -> D (D depends_on A).
    // Confirmed links: root -> X -> {A, B}, root -> D, with `X` high-priority so
    // high-priority post-processing must also preserve retention-only scope.
    server
        .import_resource(&owner, root, root, &mut a, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, a, &mut x, 0x80, 0xe0ac20, true)
        .unwrap();
    server
        .import_resource(&owner, root, root, &mut b, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, root, &mut d, 0x80, 0xe0ac20, false)
        .unwrap();
    tree.dep_child = d;
    tree.dep_on = a;
    tree.set_parent(root, x, root);
    tree.set_parent(root, a, x);
    tree.set_parent(root, b, x);
    tree.set_parent(root, d, root);
    server.reset_confirmed_share_policy_with(root, root, x, |c, obj| tree.class_parent(c, obj));
    server.reset_confirmed_share_policy_with(root, x, a, |c, obj| tree.class_parent(c, obj));
    server.reset_confirmed_share_policy_with(root, x, b, |c, obj| tree.class_parent(c, obj));

    assert!(server.free_object(root, a, &mut tree));
    // Real dependant `D` is invalidated and `A` is freed, while retained high-priority `X`
    // and unrelated `B` remain alive and usable.
    assert_eq!(tree.destroyed, [d, a]);
    assert!(server.resource_instance_id(root, x).is_some());
    assert!(server.resource_instance_id(root, b).is_some());
    assert!(server.resource_instance_id(root, a).is_none());
    assert!(server.resource_instance_id(root, d).is_none());
}

#[test]
fn unresolved_native_fallback_collects_dependants_before_destruction() {
    #[derive(Default)]
    struct Tree {
        parents: std::vec::Vec<(u32, u32, u32)>,
        destroyed: std::vec::Vec<u32>,
        dep_child: u32,
        dep_on: u32,
    }
    impl Tree {
        fn set_parent(&mut self, c: u32, h: u32, p: u32) {
            self.parents.retain(|&(cl, obj, _)| !(cl == c && obj == h));
            self.parents.push((c, h, p));
        }
    }
    impl Objects for Tree {
        fn construct(
            &mut self,
            _: &ObjectRef,
            _: &'static ResourceDescriptor,
            _: &mut [u8],
            _: &Scope,
        ) -> NvStatus {
            status::OK
        }
        fn destruct(&mut self, object: &ObjectRef) {
            self.destroyed.push(object.handle);
        }
        fn control(
            &mut self,
            _: &Caller,
            _: &ObjectRef,
            _: &ControlMethod,
            _: &mut [u8],
        ) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn class_parent(&self, c: u32, h: u32) -> Option<u32> {
            self.parents
                .iter()
                .find(|(cl, obj, _)| *cl == c && *obj == h)
                .map(|&(_, _, p)| p)
        }
        fn depends_on(&self, object: &ObjectRef, target: &ObjectRef) -> bool {
            object.handle == self.dep_child && target.handle == self.dep_on
        }
    }

    let (mut server, _, owner, root, _, _, _) = share_fixture();
    let mut tree = Tree::default();
    let (mut a, mut x, mut b, mut c) = (0x5c1u32, 0x5c2u32, 0x5c3u32, 0x5c4u32);
    // Native links: root -> A -> X, root -> B, root -> C (B depends_on X; C is confirmed child of B).
    server
        .import_resource(&owner, root, root, &mut a, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, a, &mut x, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, root, &mut b, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, root, &mut c, 0x80, 0xe0ac20, false)
        .unwrap();
    tree.dep_child = b;
    tree.dep_on = x;
    tree.set_parent(root, x, root);
    server.reset_confirmed_share_policy_with(root, root, x, |cl, obj| tree.class_parent(cl, obj));
    // Drop `X`'s class row so `in_confirmed_subtree` falls back to native membership and destroys `X`.
    tree.parents
        .retain(|&(cl, obj, _)| !(cl == root && obj == x));
    tree.set_parent(root, b, root);
    tree.set_parent(root, c, b);
    server.reset_confirmed_share_policy_with(root, b, c, |cl, obj| tree.class_parent(cl, obj));

    assert!(server.free_object(root, a, &mut tree));
    // `B` (and its confirmed-only child `C`) must be invalidated and destructed before `X`.
    let pos_c = tree.destroyed.iter().position(|&h| h == c).unwrap();
    let pos_b = tree.destroyed.iter().position(|&h| h == b).unwrap();
    let pos_x = tree.destroyed.iter().position(|&h| h == x).unwrap();
    assert!(
        pos_c < pos_b && pos_b < pos_x,
        "expected C before B before X, got {:?}",
        tree.destroyed
    );
    assert!(server.resource_meta(root, x).is_none());
    assert!(server.resource_instance_id(root, b).is_none());
    assert!(server.resource_instance_id(root, c).is_none());
}

#[test]
fn self_referential_parent_fails_closed_in_share_chain_suspended() {
    let (mut server, _, owner, root, _, _, _) = share_fixture();
    let (mut d, unmirrored, a, b, ok) = (0x5d1u32, 0x5d2u32, 0x5d3u32, 0x5d4u32, 0x5d5u32);
    server
        .import_resource(&owner, root, root, &mut d, 0x80, 0xe0ac20, false)
        .unwrap();
    let parents = [
        (root, d, d),
        (root, unmirrored, unmirrored),
        (root, a, b),
        (root, b, a),
        (root, ok, root),
    ];
    let lookup = |cl: u32, obj: u32| {
        parents
            .iter()
            .find(|(c, h, _)| *c == cl && *h == obj)
            .map(|&(_, _, p)| p)
    };
    // Make `d` diverged so `is_share_chain_suspended_with` follows `lookup` and sees `d -> d`.
    server.reset_confirmed_share_policy_with(root, d, d, lookup);
    assert!(server.is_share_chain_suspended_with(root, d, lookup));
    assert!(server.is_share_chain_suspended_with(root, unmirrored, lookup));
    assert!(server.is_share_chain_suspended_with(root, a, lookup));
    assert!(!server.is_share_chain_suspended_with(root, ok, lookup));
}

#[test]
fn invalidated_mirror_blocks_share_and_dup_checks() {
    let (mut server, _, owner, root, _, _, stranger) = share_fixture();
    let stranger = Caller {
        admin: false,
        ..stranger
    };
    let mut h = 0x5f1u32;
    server
        .import_resource(&owner, root, root, &mut h, 0x80, 0xe0ac20, false)
        .unwrap();
    let parents = [(root, h, root)];
    let lookup = |cl: u32, obj: u32| {
        parents
            .iter()
            .find(|(c, handle, _)| *c == cl && *handle == obj)
            .map(|&(_, _, p)| p)
    };
    // Client-wide DUP grant authorizes `stranger` before invalidation.
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            root,
            0,
            crate::rmapi::client::SHARE_TYPE_ALL,
            0,
            ACCESS_DUP_OBJECT,
            lookup,
        ),
        status::OK
    );
    assert_eq!(
        server.may_share_with_parent(&stranger, root, h, lookup),
        Ok(())
    );
    assert!(server.may_dup_from_device_with_parent(&stranger, 0, root, h, false, lookup));

    // Confirmed DUP with unknown/mismatched class invalidates the mirror while clearing suspension.
    assert!(
        !server.reset_confirmed_share_policy_with_class_checked(root, root, h, None, true, lookup)
    );
    assert_eq!(server.resource_instance_id(root, h), None);
    assert_eq!(
        server.may_share(&stranger, root, h),
        Err(status::RESOURCE_LOST)
    );
    assert_eq!(
        server.may_share(&owner, root, h),
        Err(status::RESOURCE_LOST)
    );
    assert_eq!(
        server.may_share_with_parent(&stranger, root, h, lookup),
        Err(status::RESOURCE_LOST)
    );
    assert!(!server.may_dup_from_device_with_parent(&stranger, 0, root, h, false, lookup));
    assert!(!server.may_dup_from_device_with_parent(&owner, 0, root, h, false, lookup));
}

#[test]
fn grant_issued_while_ancestry_unresolved_is_stripped_on_recovery() {
    let (mut server, _, owner, root, _, _, stranger) = share_fixture();
    let stranger = Caller {
        admin: false,
        ..stranger
    };
    let (p_orig, p_ok, h, h_child, p_self) = (0x5f2u32, 0x5f3u32, 0x5f4u32, 0x5f5u32, 0x5f6u32);
    for (parent, handle) in [
        (root, p_orig),
        (root, p_ok),
        (p_orig, h),
        (h, h_child),
        (root, p_self),
    ] {
        server
            .import_resource(&owner, root, parent, &mut { handle }, 0x80, 0xe0ac20, false)
            .unwrap();
    }
    let mut parents = std::vec![
        (root, p_orig, root),
        (root, p_ok, root),
        (root, h, p_ok),
        (root, p_self, p_self),
    ];
    let lookup = |ps: &[(u32, u32, u32)], cl: u32, obj: u32| {
        ps.iter()
            .find(|(c, handle, _)| *c == cl && *handle == obj)
            .map(|&(_, _, p)| p)
    };
    // Diverge `h` to unsuspended `p_ok` and `p_self` to itself, with no pending reset.
    server.reset_confirmed_share_policy_with(root, p_ok, h, |c, o| lookup(&parents, c, o));
    server.reset_confirmed_share_policy_with(root, p_self, p_self, |c, o| lookup(&parents, c, o));

    // Drop `h`'s class row so both `h` and `h_child` have unresolved ancestry.
    parents.retain(|&(c, o, _)| !(c == root && o == h));
    for target in [h, h_child] {
        assert_eq!(
            server.share_resource_with(
                &owner,
                root,
                target,
                0,
                crate::rmapi::client::SHARE_TYPE_ALL,
                0,
                ACCESS_DUP_OBJECT,
                |c, o| lookup(&parents, c, o),
            ),
            status::OK
        );
        assert!(server.strip_grants_on_unsuspend_for_test(root, target));
        assert!(!server.may_dup_from_device_with_parent(
            &stranger,
            0,
            root,
            target,
            false,
            |c, o| { lookup(&parents, c, o) }
        ));
    }
    // Self-loop ancestry also marks grants for stripping on recovery.
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            p_self,
            0,
            crate::rmapi::client::SHARE_TYPE_ALL,
            0,
            ACCESS_DUP_OBJECT,
            |c, o| lookup(&parents, c, o),
        ),
        status::OK
    );
    assert!(server.strip_grants_on_unsuspend_for_test(root, p_self));

    // Restore `h` and `p_self` under unsuspended `p_ok` and run recovery; grants must be stripped.
    parents.push((root, h, p_ok));
    parents.retain(|&(c, o, _)| !(c == root && o == p_self));
    parents.push((root, p_self, p_ok));
    server.retry_pending_policy_resets_with(root, &|c, o| lookup(&parents, c, o));
    for target in [h, h_child, p_self] {
        assert!(!server.strip_grants_on_unsuspend_for_test(root, target));
        assert!(!server.may_dup_from_device_with_parent(
            &stranger,
            0,
            root,
            target,
            false,
            |c, o| { lookup(&parents, c, o) }
        ));
    }
}

#[test]
fn class_only_child_inherits_parent_restriction_over_client_grant() {
    let (mut server, _, owner, root, dst_client, _c, stranger) = share_fixture();
    let dst_caller = Caller {
        admin: false,
        ..CALLER
    };
    let stranger = Caller {
        admin: false,
        ..stranger
    };
    let (p, c_cls, c_div) = (0x601u32, 0x602u32, 0x603u32);
    server
        .import_resource(&owner, root, root, &mut { p }, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, root, &mut { c_div }, 0x2, 0x2, false)
        .unwrap();
    let parents = [(root, p, root), (root, c_cls, p), (root, c_div, p)];
    let lookup = |cl: u32, obj: u32| {
        parents
            .iter()
            .find(|(c, handle, _)| *c == cl && *handle == obj)
            .map(|&(_, _, parent)| parent)
    };
    server.reset_confirmed_share_policy_with(root, p, c_div, lookup);
    // Client grants ALL duplication rights, while mirrored parent `p` restricts access to `dst_client`.
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            root,
            0,
            crate::rmapi::client::SHARE_TYPE_ALL,
            0,
            ACCESS_DUP_OBJECT,
            lookup,
        ),
        status::OK
    );
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            p,
            dst_client,
            crate::rmapi::client::SHARE_TYPE_CLIENT,
            0,
            ACCESS_DUP_OBJECT,
            lookup,
        ),
        status::OK
    );
    assert!(server.may_dup_from_device_with_parent(
        &dst_caller,
        dst_client,
        root,
        c_cls,
        false,
        lookup
    ));
    assert!(!server.may_dup_from_device_with_parent(&stranger, 0, root, c_cls, false, lookup));
    assert!(!server.may_dup_from_device_with_parent(&stranger, 0, root, c_div, false, lookup));
    assert_eq!(
        server.may_share_with_parent(&stranger, root, c_div, lookup),
        Err(status::INSUFFICIENT_PERMISSIONS)
    );
    // `c_div` is intentionally marked `policy_list_incomplete` on reparenting so `COMPOSE` rejects.
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            c_div,
            0,
            crate::rmapi::client::SHARE_TYPE_ALL,
            u16::from(crate::rmapi::client::SHARE_ACTION_COMPOSE)
                | u16::from(crate::rmapi::client::SHARE_ACTION_REQUIRE),
            ACCESS_DUP_OBJECT,
            lookup,
        ),
        status::INSUFFICIENT_RESOURCES
    );
    assert!(!server.may_dup_from_device_with_parent(&stranger, 0, root, c_div, false, lookup));
    // An unmodified child under `p` copies `p`'s restricted list on `COMPOSE`, not client's ALL grant.
    let c_unmod = 0x604u32;
    server
        .import_resource(&owner, root, p, &mut { c_unmod }, 0x2, 0x2, false)
        .unwrap();
    let parents2 = [
        (root, p, root),
        (root, c_cls, p),
        (root, c_div, p),
        (root, c_unmod, p),
    ];
    let lookup2 = |cl: u32, obj: u32| {
        parents2
            .iter()
            .find(|(c, handle, _)| *c == cl && *handle == obj)
            .map(|&(_, _, parent)| parent)
    };
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            c_unmod,
            0,
            crate::rmapi::client::SHARE_TYPE_ALL,
            u16::from(crate::rmapi::client::SHARE_ACTION_COMPOSE)
                | u16::from(crate::rmapi::client::SHARE_ACTION_REQUIRE),
            crate::rmapi::client::ACCESS_DEBUG,
            lookup2,
        ),
        status::OK
    );
    assert!(server.may_dup_from_device_with_parent(
        &dst_caller,
        dst_client,
        root,
        c_unmod,
        false,
        lookup2
    ));
    assert!(!server.may_dup_from_device_with_parent(&stranger, 0, root, c_unmod, false, lookup2));
}

#[test]
fn invalidated_mirrored_ancestor_blocks_live_child_with_explicit_grant() {
    let (mut server, _, owner, root, _, _, stranger) = share_fixture();
    let stranger = Caller {
        admin: false,
        ..stranger
    };
    let (p, c) = (0x611u32, 0x612u32);
    server
        .import_resource(&owner, root, root, &mut { p }, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, p, &mut { c }, 0x2, 0x2, false)
        .unwrap();
    let parents = [(root, p, root), (root, c, p)];
    let lookup = |cl: u32, obj: u32| {
        parents
            .iter()
            .find(|(cl2, handle, _)| *cl2 == cl && *handle == obj)
            .map(|&(_, _, parent)| parent)
    };
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            c,
            0,
            crate::rmapi::client::SHARE_TYPE_ALL,
            0,
            ACCESS_DUP_OBJECT,
            lookup,
        ),
        status::OK
    );
    assert_eq!(
        server.may_share_with_parent(&stranger, root, c, lookup),
        Ok(())
    );
    assert!(server.may_dup_from_device_with_parent(&stranger, 0, root, c, false, lookup));

    // Invalidate `p` via confirmed class mismatch while clearing suspension.
    assert!(
        !server.reset_confirmed_share_policy_with_class_checked(root, root, p, None, true, lookup)
    );
    assert!(server.is_share_chain_suspended_with(root, c, lookup));
    assert_eq!(
        server.may_share_with_parent(&stranger, root, c, lookup),
        Err(status::INSUFFICIENT_PERMISSIONS)
    );
    assert!(!server.may_dup_from_device_with_parent(&stranger, 0, root, c, false, lookup));

    // A grant issued on `c` while `p` is invalidated is marked and stripped once `p` recovers.
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            c,
            0,
            crate::rmapi::client::SHARE_TYPE_ALL,
            0,
            ACCESS_DUP_OBJECT,
            lookup,
        ),
        status::OK
    );
    assert!(server.strip_grants_on_unsuspend_for_test(root, c));
    assert!(server.reset_confirmed_share_policy_with_class_checked(
        root,
        root,
        p,
        Some(0x80),
        false,
        lookup,
    ));
    server.retry_pending_policy_resets_with(root, &lookup);
    assert!(!server.strip_grants_on_unsuspend_for_test(root, c));
    assert!(!server.may_dup_from_device_with_parent(&stranger, 0, root, c, false, lookup));
}

#[test]
fn outside_nested_dependant_retains_invalidated_mirror_and_destructs_once() {
    #[derive(Default)]
    struct NestedTree {
        parents: std::vec::Vec<(u32, u32, u32)>,
        destroyed: std::vec::Vec<u32>,
        nested_pairs: std::vec::Vec<(u32, u32)>,
        dep_pairs: std::vec::Vec<(u32, u32)>,
    }
    impl Objects for NestedTree {
        fn construct(
            &mut self,
            _: &ObjectRef,
            _: &'static ResourceDescriptor,
            _: &mut [u8],
            _: &Scope,
        ) -> NvStatus {
            status::OK
        }
        fn destruct(&mut self, object: &ObjectRef) {
            self.destroyed.push(object.handle);
        }
        fn control(
            &mut self,
            _: &Caller,
            _: &ObjectRef,
            _: &ControlMethod,
            _: &mut [u8],
        ) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn class_parent(&self, c: u32, h: u32) -> Option<u32> {
            self.parents
                .iter()
                .find(|(cl, obj, _)| *cl == c && *obj == h)
                .map(|&(_, _, p)| p)
        }
        fn nested_free(&self, object: &ObjectRef) -> Option<u32> {
            self.nested_pairs
                .iter()
                .find(|(owner, _)| *owner == object.handle)
                .map(|&(_, nested)| nested)
        }
        fn depends_on(&self, object: &ObjectRef, target: &ObjectRef) -> bool {
            self.dep_pairs
                .iter()
                .any(|&(dep, on)| dep == object.handle && on == target.handle)
        }
    }

    let (mut server, _, owner, root, _, _, _) = share_fixture();
    let (dev_a, dev_b, grp_a, nested_out, grp_a2, nested_detach, grp_a3, nested_after) = (
        0x621u32, 0x622u32, 0x623u32, 0x624u32, 0x625u32, 0x626u32, 0x627u32, 0x628u32,
    );
    for (parent, handle, high_priority) in [
        (root, dev_a, false),
        (root, dev_b, false),
        (dev_a, grp_a, false),
        (dev_b, nested_out, false),
        (dev_a, grp_a2, false),
        (dev_a, nested_detach, false),
        (dev_a, grp_a3, true),
        (dev_b, nested_after, false),
    ] {
        server
            .import_resource(
                &owner,
                root,
                parent,
                &mut { handle },
                0x80,
                0xe0ac20,
                high_priority,
            )
            .unwrap();
    }
    // `grp_a3` is `high_priority`, so `build_free_order` promotes it ahead of `nested_after`
    // (a direct dependant of `dev_a`), exercising `in_list == true` when `grp_a3` runs.
    let mut tree = NestedTree {
        parents: std::vec![
            (root, dev_a, root),
            (root, dev_b, root),
            (root, grp_a, dev_a),
            (root, nested_out, dev_b),
            (root, grp_a2, dev_a),
            (root, nested_detach, dev_b),
            (root, grp_a3, dev_a),
            (root, nested_after, dev_b),
        ],
        destroyed: Vec::new(),
        nested_pairs: std::vec![
            (grp_a, nested_out),
            (grp_a2, nested_detach),
            (grp_a3, nested_after),
        ],
        dep_pairs: std::vec![
            (nested_out, grp_a),
            (nested_detach, grp_a2),
            (nested_after, dev_a),
        ],
    };
    server.reset_confirmed_share_policy_with(root, dev_b, nested_detach, |c, o| {
        tree.class_parent(c, o)
    });

    assert!(server.free_object(root, dev_a, &mut tree));
    for h in [nested_out, nested_detach, nested_after] {
        assert_eq!(
            tree.destroyed.iter().filter(|&&d| d == h).count(),
            1,
            "expected handle {h:#x} to be destructed once, got {:?}",
            tree.destroyed
        );
        assert!(server.resource_meta(root, h).is_some());
        assert!(server.resource_instance_id(root, h).is_none());
    }
    assert_eq!(server.object(root, nested_detach).unwrap().parent, dev_b);
    assert!(server.free_object(root, dev_b, &mut tree));
    assert!(server.resource_meta(root, nested_out).is_none());
    assert!(server.resource_meta(root, nested_detach).is_none());
    assert!(server.resource_meta(root, nested_after).is_none());
}

#[test]
fn destroyed_native_fallback_collects_confirmed_descendants_and_retains_outside() {
    #[derive(Default)]
    struct Tree {
        parents: std::vec::Vec<(u32, u32, u32)>,
        destroyed: std::vec::Vec<u32>,
        dep_child: u32,
        dep_on: u32,
    }
    impl Tree {
        fn set_parent(&mut self, c: u32, h: u32, p: u32) {
            self.parents.retain(|&(cl, obj, _)| !(cl == c && obj == h));
            self.parents.push((c, h, p));
        }
    }
    impl Objects for Tree {
        fn construct(
            &mut self,
            _: &ObjectRef,
            _: &'static ResourceDescriptor,
            _: &mut [u8],
            _: &Scope,
        ) -> NvStatus {
            status::OK
        }
        fn destruct(&mut self, object: &ObjectRef) {
            self.destroyed.push(object.handle);
        }
        fn control(
            &mut self,
            _: &Caller,
            _: &ObjectRef,
            _: &ControlMethod,
            _: &mut [u8],
        ) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn class_parent(&self, c: u32, h: u32) -> Option<u32> {
            self.parents
                .iter()
                .find(|(cl, obj, _)| *cl == c && *obj == h)
                .map(|&(_, _, p)| p)
        }
        fn depends_on(&self, object: &ObjectRef, target: &ObjectRef) -> bool {
            object.handle == self.dep_child && target.handle == self.dep_on
        }
    }

    let (mut server, _, owner, root, _, _, _) = share_fixture();
    let mut tree = Tree::default();
    let (a, x, y, w) = (0x5e1u32, 0x5e2u32, 0x5e3u32, 0x5e4u32);
    let (z_out, outside, b) = (0x5e5u32, 0x5e6u32, 0x5e7u32);
    let (q_out, u_missing, u_orig) = (0x5e8u32, 0x5e9u32, 0x5eau32);
    // Native links:
    //   root -> A -> X -> Z_out
    //   root -> A -> Q_out
    //   root -> Y, root -> W (confirmed chain X -> Y -> W)
    //   root -> outside, root -> u_orig -> U_missing, root -> B (B depends_on X)
    for (parent, handle) in [
        (root, a),
        (a, x),
        (x, z_out),
        (a, q_out),
        (root, y),
        (root, w),
        (root, outside),
        (root, u_orig),
        (u_orig, u_missing),
        (root, b),
    ] {
        server
            .import_resource(&owner, root, parent, &mut { handle }, 0x80, 0xe0ac20, false)
            .unwrap();
    }
    tree.dep_child = b;
    tree.dep_on = x;
    tree.set_parent(root, outside, root);
    tree.set_parent(root, b, root);
    // Diverge X to root first, then drop X's class row so X is destroyed as an unresolved fallback.
    tree.set_parent(root, x, root);
    server.reset_confirmed_share_policy_with(root, root, x, |cl, obj| tree.class_parent(cl, obj));
    tree.parents
        .retain(|&(cl, obj, _)| !(cl == root && obj == x));
    // Confirmed descendants under destroyed fallback X: Y -> W (neither is natively under A or X).
    tree.set_parent(root, y, x);
    server.reset_confirmed_share_policy_with(root, x, y, |cl, obj| tree.class_parent(cl, obj));
    tree.set_parent(root, w, y);
    server.reset_confirmed_share_policy_with(root, y, w, |cl, obj| tree.class_parent(cl, obj));
    // Native-only child under X whose confirmed parent is `outside`.
    tree.set_parent(root, z_out, outside);
    server.reset_confirmed_share_policy_with(root, outside, z_out, |cl, obj| {
        tree.class_parent(cl, obj)
    });
    // Native-only child under A whose confirmed parent is `u_missing` (outside A, missing class row).
    tree.set_parent(root, u_missing, root);
    server.reset_confirmed_share_policy_with(root, root, u_missing, |cl, obj| {
        tree.class_parent(cl, obj)
    });
    tree.parents
        .retain(|&(cl, obj, _)| !(cl == root && obj == u_missing));
    tree.set_parent(root, q_out, u_missing);
    server.reset_confirmed_share_policy_with(root, u_missing, q_out, |cl, obj| {
        tree.class_parent(cl, obj)
    });

    assert!(server.free_object(root, a, &mut tree));
    let pos_w = tree.destroyed.iter().position(|&h| h == w).unwrap();
    let pos_y = tree.destroyed.iter().position(|&h| h == y).unwrap();
    let pos_b = tree.destroyed.iter().position(|&h| h == b).unwrap();
    let pos_x = tree.destroyed.iter().position(|&h| h == x).unwrap();
    assert!(
        pos_w < pos_y && pos_y < pos_x && pos_b < pos_x,
        "expected W before Y before X and B before X, got {:?}",
        tree.destroyed
    );
    assert!(server.resource_meta(root, x).is_none());
    assert!(server.resource_meta(root, y).is_none());
    assert!(server.resource_meta(root, w).is_none());
    assert!(server.resource_meta(root, b).is_some());
    assert!(server.resource_instance_id(root, b).is_none());
    assert!(!tree.destroyed.contains(&z_out));
    assert!(server.resource_instance_id(root, z_out).is_some());
    assert!(!tree.destroyed.contains(&q_out));
    assert!(server.resource_instance_id(root, q_out).is_some());
    assert_eq!(server.object(root, z_out).unwrap().parent, outside);
    assert_eq!(server.object(root, q_out).unwrap().parent, u_missing);
}

#[test]
fn native_fallback_is_gated_to_freed_native_subtree_and_true_dependants_invalidate() {
    #[derive(Default)]
    struct Tree {
        parents: std::vec::Vec<(u32, u32, u32)>,
        destroyed: std::vec::Vec<u32>,
        dep_child: u32,
        dep_on: u32,
    }
    impl Tree {
        fn set_parent(&mut self, c: u32, h: u32, p: u32) {
            self.parents.retain(|&(cl, obj, _)| !(cl == c && obj == h));
            self.parents.push((c, h, p));
        }
    }
    impl Objects for Tree {
        fn construct(
            &mut self,
            _: &ObjectRef,
            _: &'static ResourceDescriptor,
            _: &mut [u8],
            _: &Scope,
        ) -> NvStatus {
            status::OK
        }
        fn destruct(&mut self, object: &ObjectRef) {
            self.destroyed.push(object.handle);
        }
        fn control(
            &mut self,
            _: &Caller,
            _: &ObjectRef,
            _: &ControlMethod,
            _: &mut [u8],
        ) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn class_parent(&self, c: u32, h: u32) -> Option<u32> {
            self.parents
                .iter()
                .find(|(cl, obj, _)| *cl == c && *obj == h)
                .map(|&(_, _, p)| p)
        }
        fn depends_on(&self, object: &ObjectRef, target: &ObjectRef) -> bool {
            object.handle == self.dep_child && target.handle == self.dep_on
        }
    }

    // 1. Outside dependant `D` has confirmed child `Z` (outside `A`'s native subtree) with
    //    native-only child `C` (confirmed parent `root`). Freeing `A` must keep `C` live.
    let (mut server, _, owner, root, _, _, _) = share_fixture();
    let mut tree = Tree::default();
    let (mut a, mut d, mut z, mut c) = (0x5d1u32, 0x5d2u32, 0x5d3u32, 0x5d4u32);
    server
        .import_resource(&owner, root, root, &mut a, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, root, &mut d, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, root, &mut z, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, z, &mut c, 0x80, 0xe0ac20, false)
        .unwrap();
    tree.dep_child = d;
    tree.dep_on = a;
    tree.set_parent(root, a, root);
    tree.set_parent(root, d, root);
    tree.set_parent(root, z, d);
    tree.set_parent(root, c, root);
    server.reset_confirmed_share_policy_with(root, d, z, |cl, obj| tree.class_parent(cl, obj));
    server.reset_confirmed_share_policy_with(root, root, c, |cl, obj| tree.class_parent(cl, obj));
    assert!(server.free_object(root, a, &mut tree));
    assert!(server.resource_instance_id(root, c).is_some());
    assert!(!tree.destroyed.contains(&c));
    assert!(server.resource_instance_id(root, d).is_none());
    assert!(server.resource_instance_id(root, z).is_none());

    // 2. When `Z` lies inside `A`'s native subtree, `C` is still detached to `root` and retained.
    let (mut server, _, owner, root, _, _, _) = share_fixture();
    let mut tree = Tree::default();
    let (mut a, mut d, mut z, mut c) = (0x5e1u32, 0x5e2u32, 0x5e3u32, 0x5e4u32);
    server
        .import_resource(&owner, root, root, &mut a, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, root, &mut d, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, a, &mut z, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, z, &mut c, 0x80, 0xe0ac20, false)
        .unwrap();
    tree.dep_child = d;
    tree.dep_on = a;
    tree.set_parent(root, a, root);
    tree.set_parent(root, d, root);
    tree.set_parent(root, z, d);
    tree.set_parent(root, c, root);
    server.reset_confirmed_share_policy_with(root, d, z, |cl, obj| tree.class_parent(cl, obj));
    server.reset_confirmed_share_policy_with(root, root, c, |cl, obj| tree.class_parent(cl, obj));
    assert!(server.free_object(root, a, &mut tree));
    assert!(server.resource_instance_id(root, c).is_some());
    assert_eq!(server.object(root, c).map(|o| o.parent), Some(root));
    assert!(!tree.destroyed.contains(&c));

    // 3. True dependant `H` (native `A -> H`, confirmed `root -> H`, `depends_on(H, A)`) must be
    //    invalidated, destructed, and detached from removed native parent `A`.
    let (mut server, _, owner, root, _, _, _) = share_fixture();
    let mut tree = Tree::default();
    let (mut a, mut h) = (0x5f1u32, 0x5f2u32);
    server
        .import_resource(&owner, root, root, &mut a, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, a, &mut h, 0x80, 0xe0ac20, false)
        .unwrap();
    tree.dep_child = h;
    tree.dep_on = a;
    tree.set_parent(root, a, root);
    tree.set_parent(root, h, root);
    server.reset_confirmed_share_policy_with(root, root, h, |cl, obj| tree.class_parent(cl, obj));
    assert!(server.free_object(root, a, &mut tree));
    assert!(server.resource_instance_id(root, h).is_none());
    assert_eq!(tree.destroyed, [h, a]);
    assert_eq!(server.object(root, h).map(|o| o.parent), Some(root));

    // 4. Native `A -> H -> K`, confirmed `root -> H -> K`, `depends_on(H, A)`: when `H` is
    //    initially visited via native fallback and later marked as a dependant hit, its confirmed
    //    child `K` must also be invalidated and destructed.
    let (mut server, _, owner, root, _, _, _) = share_fixture();
    let mut tree = Tree::default();
    let (mut a, mut h, mut k) = (0x5f9u32, 0x5fau32, 0x5fbu32);
    server
        .import_resource(&owner, root, root, &mut a, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, a, &mut h, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, h, &mut k, 0x80, 0xe0ac20, false)
        .unwrap();
    tree.dep_child = h;
    tree.dep_on = a;
    tree.set_parent(root, a, root);
    tree.set_parent(root, h, root);
    tree.set_parent(root, k, h);
    server.reset_confirmed_share_policy_with(root, root, h, |cl, obj| tree.class_parent(cl, obj));
    assert!(server.free_object(root, a, &mut tree));
    assert!(server.resource_instance_id(root, h).is_none());
    assert!(server.resource_instance_id(root, k).is_none());
    assert!(tree.destroyed.contains(&h) && tree.destroyed.contains(&k));

    // 5. Native `root -> A`, `root -> Z -> C`; confirmed `A -> Z`, `root -> C`: removing `Z`
    //    through `A`'s confirmed subtree must still detach surviving native-only child `C` to
    //    `root` so child allocation under `C` succeeds afterward.
    let (mut server, _, owner, root, _, _, _) = share_fixture();
    let mut tree = Tree::default();
    let (mut a, mut z, mut c, mut child) = (0x5fcu32, 0x5fdu32, 0x5feu32, 0x5ffu32);
    server
        .import_resource(&owner, root, root, &mut a, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, root, &mut z, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, z, &mut c, 0x80, 0xe0ac20, false)
        .unwrap();
    tree.set_parent(root, a, root);
    tree.set_parent(root, z, a);
    tree.set_parent(root, c, root);
    server.reset_confirmed_share_policy_with(root, a, z, |cl, obj| tree.class_parent(cl, obj));
    server.reset_confirmed_share_policy_with(root, root, c, |cl, obj| tree.class_parent(cl, obj));
    assert!(server.free_object(root, a, &mut tree));
    assert!(server.resource_meta(root, z).is_none());
    assert!(server.resource_instance_id(root, c).is_some());
    assert_eq!(server.object(root, c).map(|o| o.parent), Some(root));
    assert!(!tree.destroyed.contains(&c));
    assert!(server
        .import_resource(&owner, root, c, &mut child, 0x80, 0xe0ac20, false)
        .is_ok());
}

#[test]
fn may_share_with_parent_resolves_diverged_parent_and_fails_closed_when_missing() {
    #[derive(Default)]
    struct Tree {
        parents: std::vec::Vec<(u32, u32, u32)>,
    }
    impl Tree {
        fn set_parent(&mut self, c: u32, h: u32, p: u32) {
            self.parents.retain(|&(cl, obj, _)| !(cl == c && obj == h));
            self.parents.push((c, h, p));
        }
        fn class_parent(&self, c: u32, h: u32) -> Option<u32> {
            self.parents
                .iter()
                .find(|(cl, obj, _)| *cl == c && *obj == h)
                .map(|&(_, _, p)| p)
        }
    }

    let (mut server, _, owner, root, _, _, stranger) = share_fixture();
    let mut tree = Tree::default();
    let (mut old_parent, mut new_parent, mut h) = (0x610u32, 0x611u32, 0x612u32);
    server
        .import_resource(&owner, root, root, &mut old_parent, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, root, &mut new_parent, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, old_parent, &mut h, 0x80, 0xe0ac20, false)
        .unwrap();
    tree.set_parent(root, old_parent, root);
    tree.set_parent(root, new_parent, root);
    tree.set_parent(root, h, new_parent);
    // Confirmed reallocation moves `h` under `new_parent` (diverging from `old_parent`).
    server.reset_confirmed_share_policy_with(root, new_parent, h, |cl, obj| {
        tree.class_parent(cl, obj)
    });
    assert_eq!(
        server.share_resource_with(&owner, root, h, 0, 1, 0, ACCESS_DUP_OBJECT, |cl, obj| {
            tree.class_parent(cl, obj)
        }),
        status::OK
    );
    // Resolver-free `may_share` stays fail-closed on a diverged parent.
    assert_eq!(
        server.may_share(&stranger, root, h),
        Err(status::INSUFFICIENT_PERMISSIONS)
    );
    // Unresolved parent lookup also stays fail-closed.
    assert_eq!(
        server.may_share_with_parent(&stranger, root, h, |_, _| None),
        Err(status::INSUFFICIENT_PERMISSIONS)
    );
    // Confirmed class-parent lookup allows the freshly granted share.
    assert_eq!(
        server.may_share_with_parent(&stranger, root, h, |cl, obj| tree.class_parent(cl, obj)),
        Ok(())
    );
}

#[test]
fn reset_confirmed_share_policy_clears_invalidated_and_advances_instance_id() {
    const DEVICE: u32 = 0x100;
    const SUBDEVICE: u32 = 0x101;
    const SPACE: u32 = 0x110;
    const CMD: u32 = 0x2080_0102;
    let mut server = std::boxed::Box::new(Server::<4, 64>::new());
    let mut objects = Dependant {
        dependant: SUBDEVICE,
        owner: SPACE,
        controlled: Vec::new(),
    };
    let mut request = Alloc {
        root: 0,
        parent: 0,
        new: 0,
        class: 0x41,
        flags: 0,
    };
    assert_eq!(
        server.alloc(&CALLER, &mut request, false, &mut [], &mut objects),
        status::OK
    );
    let root = request.new;
    for (parent, handle, class) in [
        (root, DEVICE, 0x80),
        (DEVICE, SUBDEVICE, 0x2080),
        (DEVICE, SPACE, 0x90f1),
    ] {
        let size = resources::parameter_size(class, true).unwrap() as usize;
        let mut params = std::vec![0u8; size];
        let mut alloc = Alloc {
            root,
            parent,
            new: handle,
            class,
            flags: 0,
        };
        assert_eq!(
            server.alloc(&CALLER, &mut alloc, true, &mut params, &mut objects),
            status::OK
        );
    }
    let old_id = server.resource_instance_id(root, SUBDEVICE).unwrap();
    assert_eq!(
        server.free(&CALLER, root, SPACE, &mut objects).status,
        status::OK
    );
    assert_eq!(server.resource_instance_id(root, SUBDEVICE), None);
    let ctrl_req = Control {
        client: root,
        object: SUBDEVICE,
        cmd: CMD,
        flags: 0,
        params_size: 564,
        pointer_nonnull: true,
    };
    assert_eq!(
        server.control(
            &CALLER,
            &ctrl_req,
            &mut [0; 564],
            &EMPTY,
            &mut objects,
            &mut UserWrites::default(),
        ),
        status::RESOURCE_LOST
    );

    // Unknown (`None`) or unmirrored classes keep the retained mirror fail-closed.
    assert!(!server.reset_confirmed_share_policy_with_class(
        root,
        DEVICE,
        SUBDEVICE,
        None,
        |_, _| None
    ));
    assert_eq!(server.resource_instance_id(root, SUBDEVICE), None);
    assert_eq!(
        server.control(
            &CALLER,
            &ctrl_req,
            &mut [0; 564],
            &EMPTY,
            &mut objects,
            &mut UserWrites::default(),
        ),
        status::RESOURCE_LOST
    );
    assert!(!server.reset_confirmed_share_policy_with_class(
        root,
        DEVICE,
        SUBDEVICE,
        Some(0xdead_beef),
        |_, _| None,
    ));
    assert_eq!(server.resource_instance_id(root, SUBDEVICE), None);

    // Same-class confirmation clears `invalidated`, advances `instance_id`, and restores control.
    assert!(server.reset_confirmed_share_policy_with_class(
        root,
        DEVICE,
        SUBDEVICE,
        Some(0x2080),
        |_, _| None,
    ));
    let new_id = server
        .resource_instance_id(root, SUBDEVICE)
        .expect("confirmed alloc clears invalidated");
    assert_ne!(new_id, old_id);
    assert_eq!(
        server.control(
            &CALLER,
            &ctrl_req,
            &mut [0; 564],
            &EMPTY,
            &mut objects,
            &mut UserWrites::default(),
        ),
        status::OK
    );

    // Different-class confirmation replaces `class`, `internal_class`, and `high_priority`.
    let expected_desc = resources::lookup(0x0080).unwrap();
    assert!(server.reset_confirmed_share_policy_with_class(
        root,
        DEVICE,
        SUBDEVICE,
        Some(0x0080),
        |_, _| None,
    ));
    let diff_id = server.resource_instance_id(root, SUBDEVICE).unwrap();
    assert_ne!(diff_id, new_id);
    assert_eq!(
        server.resource_meta(root, SUBDEVICE),
        Some((
            0x0080,
            expected_desc.internal_class,
            expected_desc.free_priority != 0
        ))
    );
}

#[test]
fn live_mirror_invalidates_only_on_explicit_mismatch_or_unmirrored_class() {
    const DEVICE: u32 = 0x100;
    const SUBDEVICE: u32 = 0x101;
    const CMD: u32 = 0x2080_0102;
    let mut server = std::boxed::Box::new(Server::<4, 64>::new());
    let mut objects = Dependant {
        dependant: 0,
        owner: 0,
        controlled: Vec::new(),
    };
    let mut request = Alloc {
        root: 0,
        parent: 0,
        new: 0,
        class: 0x41,
        flags: 0,
    };
    assert_eq!(
        server.alloc(&CALLER, &mut request, false, &mut [], &mut objects),
        status::OK
    );
    let root = request.new;
    for (parent, handle, class) in [(root, DEVICE, 0x80), (DEVICE, SUBDEVICE, 0x2080)] {
        let size = resources::parameter_size(class, true).unwrap() as usize;
        let mut params = std::vec![0u8; size];
        let mut alloc = Alloc {
            root,
            parent,
            new: handle,
            class,
            flags: 0,
        };
        assert_eq!(
            server.alloc(&CALLER, &mut alloc, true, &mut params, &mut objects),
            status::OK
        );
    }
    let ctrl_req = Control {
        client: root,
        object: SUBDEVICE,
        cmd: CMD,
        flags: 0,
        params_size: 564,
        pointer_nonnull: true,
    };
    // Unknown class (`None`, `class_mismatch = false`) leaves a live mirror usable.
    assert!(!server.reset_confirmed_share_policy_with_class_checked(
        root,
        DEVICE,
        SUBDEVICE,
        None,
        false,
        |_, _| None,
    ));
    assert!(server.resource_instance_id(root, SUBDEVICE).is_some());
    assert_eq!(
        server.control(
            &CALLER,
            &ctrl_req,
            &mut [0; 564],
            &EMPTY,
            &mut objects,
            &mut UserWrites::default(),
        ),
        status::OK
    );

    // Explicit `class_mismatch = true` invalidates the live mirror without mutating its class.
    assert!(!server.reset_confirmed_share_policy_with_class_checked(
        root,
        DEVICE,
        SUBDEVICE,
        None,
        true,
        |_, _| None,
    ));
    assert_eq!(server.resource_instance_id(root, SUBDEVICE), None);
    assert_eq!(
        server.resource_meta(root, SUBDEVICE).map(|(c, _, _)| c),
        Some(0x2080)
    );
    assert_eq!(
        server.control(
            &CALLER,
            &ctrl_req,
            &mut [0; 564],
            &EMPTY,
            &mut objects,
            &mut UserWrites::default(),
        ),
        status::RESOURCE_LOST
    );

    // A later matching confirmation clears `invalidated`.
    assert!(server.reset_confirmed_share_policy_with_class_checked(
        root,
        DEVICE,
        SUBDEVICE,
        Some(0x2080),
        false,
        |_, _| None,
    ));
    assert!(server.resource_instance_id(root, SUBDEVICE).is_some());
    assert_eq!(
        server.control(
            &CALLER,
            &ctrl_req,
            &mut [0; 564],
            &EMPTY,
            &mut objects,
            &mut UserWrites::default(),
        ),
        status::OK
    );

    // Unmirrored replacement class on a live mirror also invalidates it.
    assert!(!server.reset_confirmed_share_policy_with_class_checked(
        root,
        DEVICE,
        SUBDEVICE,
        Some(0xdead_beef),
        false,
        |_, _| None,
    ));
    assert_eq!(server.resource_instance_id(root, SUBDEVICE), None);
    assert_eq!(
        server.control(
            &CALLER,
            &ctrl_req,
            &mut [0; 564],
            &EMPTY,
            &mut objects,
            &mut UserWrites::default(),
        ),
        status::RESOURCE_LOST
    );
}

#[test]
fn compose_require_on_child_copies_strip_grants_from_suspended_parent() {
    let (mut server, _, owner, root, _b, _c, stranger) = share_fixture();
    let mut parents: std::vec::Vec<(u32, u32, u32)> = std::vec::Vec::new();
    let lookup = |ps: &[(u32, u32, u32)], c: u32, h: u32| {
        ps.iter()
            .rev()
            .find(|(cl, obj, _)| *cl == c && *obj == h)
            .map(|&(_, _, p)| p)
    };
    let (mut p, mut h, mut c) = (0x631u32, 0x632u32, 0x633u32);
    server
        .import_resource(&owner, root, root, &mut p, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, p, &mut h, 0x80, 0xe0ac20, false)
        .unwrap();
    parents.extend([(root, p, root), (root, h, p)]);

    // Suspend ancestor `p`, grant temporary ALL dup access on `h`, then import child `c` under `h`.
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree_with(root, p, |cl, obj| lookup(&parents, cl, obj));
    assert_eq!(
        server.share_resource_with(&owner, root, h, 0, 1, 0, ACCESS_DUP_OBJECT, |cl, obj| {
            lookup(&parents, cl, obj)
        }),
        status::OK
    );
    assert!(server.strip_grants_on_unsuspend_for_test(root, h));
    server
        .import_resource(&owner, root, h, &mut c, 0x2, 0x2, false)
        .unwrap();
    parents.push((root, c, h));

    // Applying COMPOSE REQUIRE on `c` copies `h`'s temporary grant and must propagate
    // `strip_grants_on_unsuspend` so recovery strips the copied grant while keeping REQUIRE.
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            c,
            0,
            1,
            u16::from(crate::rmapi::client::SHARE_ACTION_COMPOSE)
                | u16::from(crate::rmapi::client::SHARE_ACTION_REQUIRE),
            ACCESS_DUP_OBJECT,
            |cl, obj| lookup(&parents, cl, obj),
        ),
        status::OK
    );
    assert!(server.strip_grants_on_unsuspend_for_test(root, c));

    // Unsuspending `p` strips the temporary grant on both `h` and `c`.
    server.clear_share_suspended_with(root, p, |cl, obj| lookup(&parents, cl, obj));
    assert!(!server.strip_grants_on_unsuspend_for_test(root, h));
    assert!(!server.strip_grants_on_unsuspend_for_test(root, c));
    assert!(
        !server.may_dup_from_device_with_parent(&stranger, 0, root, h, false, |cl, obj| {
            lookup(&parents, cl, obj)
        })
    );
    assert!(
        !server.may_dup_from_device_with_parent(&stranger, 0, root, c, false, |cl, obj| {
            lookup(&parents, cl, obj)
        })
    );

    // Also confirm a copied temporary grant with a REQUIRE CLIENT restriction strips the grant
    // on unsuspend while preserving the REQUIRE restriction against later ALL grants.
    let mut c2 = 0x634u32;
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree_with(root, p, |cl, obj| lookup(&parents, cl, obj));
    assert_eq!(
        server.share_resource_with(&owner, root, h, 0, 1, 0, ACCESS_DUP_OBJECT, |cl, obj| {
            lookup(&parents, cl, obj)
        }),
        status::OK
    );
    server
        .import_resource(&owner, root, h, &mut c2, 0x2, 0x2, false)
        .unwrap();
    parents.push((root, c2, h));
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            c2,
            root,
            crate::rmapi::client::SHARE_TYPE_CLIENT,
            u16::from(crate::rmapi::client::SHARE_ACTION_COMPOSE)
                | u16::from(crate::rmapi::client::SHARE_ACTION_REQUIRE),
            ACCESS_DUP_OBJECT,
            |cl, obj| lookup(&parents, cl, obj),
        ),
        status::OK
    );
    assert!(server.strip_grants_on_unsuspend_for_test(root, c2));
    server.clear_share_suspended_with(root, p, |cl, obj| lookup(&parents, cl, obj));
    assert!(!server.strip_grants_on_unsuspend_for_test(root, c2));
    assert!(
        !server.may_dup_from_device_with_parent(&stranger, 0, root, c2, false, |cl, obj| {
            lookup(&parents, cl, obj)
        })
    );
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            c2,
            0,
            crate::rmapi::client::SHARE_TYPE_ALL,
            u16::from(crate::rmapi::client::SHARE_ACTION_COMPOSE),
            ACCESS_DUP_OBJECT,
            |cl, obj| lookup(&parents, cl, obj),
        ),
        status::OK
    );
    assert!(
        !server.may_dup_from_device_with_parent(&stranger, 0, root, c2, false, |cl, obj| {
            lookup(&parents, cl, obj)
        })
    );
}

#[test]
fn compose_require_on_child_copies_strip_grants_from_pending_reset_parent() {
    let (mut server, _, owner, root, _b, _c, stranger) = share_fixture();
    let stranger = Caller {
        admin: false,
        ..stranger
    };
    let mut parents: std::vec::Vec<(u32, u32, u32)> = std::vec::Vec::new();
    let lookup = |ps: &[(u32, u32, u32)], c: u32, h: u32| {
        ps.iter()
            .rev()
            .find(|(cl, obj, _)| *cl == c && *obj == h)
            .map(|&(_, _, p)| p)
    };
    let (mut p, mut x, mut c) = (0x641u32, 0x642u32, 0x643u32);
    server
        .import_resource(&owner, root, root, &mut p, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, p, &mut x, 0x2, 0x2, false)
        .unwrap();
    parents.extend([(root, p, root), (root, x, p)]);

    // Give `p` an initial policy so reusing `p` while child `x` is retained takes the
    // deferred reset branch: strips grants and sets `pending_policy_reset` with no strip marker.
    assert_eq!(
        server.share_resource_with(&owner, root, p, 0, 1, 0, ACCESS_DUP_OBJECT, |cl, obj| {
            lookup(&parents, cl, obj)
        }),
        status::OK
    );
    server.reset_confirmed_share_policy_with(root, root, p, |cl, obj| lookup(&parents, cl, obj));
    assert!(!server.strip_grants_on_unsuspend_for_test(root, p));

    // Suspend `p` itself and add an ALL grant directly on `p` (stays pending-only: no strip flag).
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree_with(root, p, |cl, obj| lookup(&parents, cl, obj));
    assert_eq!(
        server.share_resource_with(&owner, root, p, 0, 1, 0, ACCESS_DUP_OBJECT, |cl, obj| {
            lookup(&parents, cl, obj)
        }),
        status::OK
    );
    assert!(!server.strip_grants_on_unsuspend_for_test(root, p));

    // Import child `c` under `p` and apply COMPOSE REQUIRE ALL on `c`. Because `p` has
    // `pending_policy_reset`, `c` must record `strip_grants_on_unsuspend`.
    server
        .import_resource(&owner, root, p, &mut c, 0x2, 0x2, false)
        .unwrap();
    parents.push((root, c, p));
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            c,
            0,
            crate::rmapi::client::SHARE_TYPE_ALL,
            u16::from(crate::rmapi::client::SHARE_ACTION_COMPOSE)
                | u16::from(crate::rmapi::client::SHARE_ACTION_REQUIRE),
            ACCESS_DUP_OBJECT,
            |cl, obj| lookup(&parents, cl, obj),
        ),
        status::OK
    );
    assert!(server.strip_grants_on_unsuspend_for_test(root, c));

    // Unsuspending `p` clears the transient ALL grant on both `p` and `c`.
    server.clear_share_suspended_with(root, p, |cl, obj| lookup(&parents, cl, obj));
    assert!(!server.strip_grants_on_unsuspend_for_test(root, c));
    assert!(
        !server.may_dup_from_device_with_parent(&stranger, 0, root, p, false, |cl, obj| {
            lookup(&parents, cl, obj)
        })
    );
    assert!(
        !server.may_dup_from_device_with_parent(&stranger, 0, root, c, false, |cl, obj| {
            lookup(&parents, cl, obj)
        })
    );

    // Unsuspended control: when neither `p2` nor `c2` is suspended, `pending_policy_reset`
    // (waiting on live child `x2`) must NOT mark `c2`'s new COMPOSE grant as strip-on-unsuspend.
    let (mut p2, mut x2, mut c2, mut other) = (0x651u32, 0x652u32, 0x653u32, 0x654u32);
    server
        .import_resource(&owner, root, root, &mut p2, 0x80, 0xe0ac20, false)
        .unwrap();
    server
        .import_resource(&owner, root, p2, &mut x2, 0x2, 0x2, false)
        .unwrap();
    server
        .import_resource(&owner, root, root, &mut other, 0x2, 0x2, false)
        .unwrap();
    parents.extend([(root, p2, root), (root, x2, p2), (root, other, root)]);
    assert_eq!(
        server.share_resource_with(&owner, root, p2, 0, 1, 0, ACCESS_DUP_OBJECT, |cl, obj| {
            lookup(&parents, cl, obj)
        }),
        status::OK
    );
    server.reset_confirmed_share_policy_with(root, root, p2, |cl, obj| lookup(&parents, cl, obj));
    assert!(!server.strip_grants_on_unsuspend_for_test(root, p2));

    server
        .import_resource(&owner, root, p2, &mut c2, 0x2, 0x2, false)
        .unwrap();
    parents.push((root, c2, p2));
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            c2,
            0,
            crate::rmapi::client::SHARE_TYPE_ALL,
            u16::from(crate::rmapi::client::SHARE_ACTION_COMPOSE),
            ACCESS_DUP_OBJECT,
            |cl, obj| lookup(&parents, cl, obj),
        ),
        status::OK
    );
    assert!(!server.strip_grants_on_unsuspend_for_test(root, c2));

    // A client-wide retry triggered by an unrelated handle must keep `c2`'s grant live.
    server.clear_share_suspended_with(root, other, |cl, obj| lookup(&parents, cl, obj));
    assert!(
        server.may_dup_from_device_with_parent(&stranger, 0, root, c2, false, |cl, obj| {
            lookup(&parents, cl, obj)
        })
    );
}

#[test]
fn compose_require_on_child_copies_strip_grants_from_directly_suspended_parent() {
    let (mut server, _, owner, root, _b, _c, stranger) = share_fixture();
    let stranger = Caller {
        admin: false,
        ..stranger
    };
    let mut parents: std::vec::Vec<(u32, u32, u32)> = std::vec::Vec::new();
    let lookup = |ps: &[(u32, u32, u32)], c: u32, h: u32| {
        ps.iter()
            .rev()
            .find(|(cl, obj, _)| *cl == c && *obj == h)
            .map(|&(_, _, p)| p)
    };
    let (mut h, mut c) = (0x661u32, 0x662u32);
    server
        .import_resource(&owner, root, root, &mut h, 0x80, 0xe0ac20, false)
        .unwrap();
    parents.push((root, h, root));

    // Suspend `h` directly (without any prior `pending_policy_reset`), then add an ALL grant on `h`.
    assert!(server.reserve_share_suspended(1));
    server.suspend_share_policy_subtree_with(root, h, |cl, obj| lookup(&parents, cl, obj));
    assert_eq!(
        server.share_resource_with(&owner, root, h, 0, 1, 0, ACCESS_DUP_OBJECT, |cl, obj| {
            lookup(&parents, cl, obj)
        }),
        status::OK
    );
    assert!(!server.strip_grants_on_unsuspend_for_test(root, h));

    // Child `c` applies COMPOSE REQUIRE ALL, copying the grant from directly suspended `h`.
    server
        .import_resource(&owner, root, h, &mut c, 0x2, 0x2, false)
        .unwrap();
    parents.push((root, c, h));
    assert_eq!(
        server.share_resource_with(
            &owner,
            root,
            c,
            0,
            crate::rmapi::client::SHARE_TYPE_ALL,
            u16::from(crate::rmapi::client::SHARE_ACTION_COMPOSE)
                | u16::from(crate::rmapi::client::SHARE_ACTION_REQUIRE),
            ACCESS_DUP_OBJECT,
            |cl, obj| lookup(&parents, cl, obj),
        ),
        status::OK
    );
    assert!(server.strip_grants_on_unsuspend_for_test(root, c));

    // Recovery mirrors `on_gsp_object_alloc_confirmed`: unsuspend strips the copied grant
    // from `c`, and confirmed reset strips the grant from `h`, while keeping `c`'s REQUIRE entry.
    server.clear_share_suspended_with(root, h, |cl, obj| lookup(&parents, cl, obj));
    server.reset_confirmed_share_policy_with(root, root, h, |cl, obj| lookup(&parents, cl, obj));
    assert!(!server.strip_grants_on_unsuspend_for_test(root, c));
    assert!(
        !server.may_dup_from_device_with_parent(&stranger, 0, root, h, false, |cl, obj| {
            lookup(&parents, cl, obj)
        })
    );
    assert!(
        !server.may_dup_from_device_with_parent(&stranger, 0, root, c, false, |cl, obj| {
            lookup(&parents, cl, obj)
        })
    );
    // Re-granting ALL on `h` must still be withheld on `c` by its preserved REQUIRE restriction.
    assert_eq!(
        server.share_resource_with(&owner, root, h, 0, 1, 0, ACCESS_DUP_OBJECT, |cl, obj| {
            lookup(&parents, cl, obj)
        }),
        status::OK
    );
    assert!(
        server.may_dup_from_device_with_parent(&stranger, 0, root, h, false, |cl, obj| {
            lookup(&parents, cl, obj)
        })
    );
    assert!(
        !server.may_dup_from_device_with_parent(&stranger, 0, root, c, false, |cl, obj| {
            lookup(&parents, cl, obj)
        })
    );
}

/// 0x100 is `RMCTRL_FLAGS_API_LOCK_READONLY`, 0x40 `ROUTE_TO_PHYSICAL`, 0x40_0000 `NO_API_LOCK`.
#[test]
fn parked_controls_are_under_stocks_read_lock() {
    use crate::rmapi::{control_table::METHODS, server::PARKED_CONTROLS};
    for cmd in PARKED_CONTROLS {
        let mut methods = METHODS.iter().filter(|m| m.id == cmd).peekable();
        assert!(methods.peek().is_some(), "{cmd:#x}");
        assert!(
            methods.all(|m| m.flags & 0x140 != 0 && m.flags & 0x40_0000 == 0),
            "{cmd:#x}"
        );
    }
}
