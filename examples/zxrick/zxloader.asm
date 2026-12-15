; Tape loader for the 128K player (zxz80.py builds the .tap): BASIC loads this at $6000 and calls it.
; It reads the headerless blocks that follow - banks 0, 1, 3, 4, 6, 7 (16K each, paged in at $C000), bank 2
; ($8000, 16K), then $7600-$7FFF of bank 5 - with the 48K ROM's LD-BYTES, then pages bank 0 back and starts
; the player. A load error stops with a red border.
LD_BYTES equ $0556
START    equ $8000              ; the player's entry (patched by zxz80.py if it moves)

        org $6000
        di
        ld hl, banks
nextb:  ld a, (hl)
        cp $FF
        jr z, hibank
        or $10                  ; 48K ROM paged (LD-BYTES lives there)
        ld bc, $7FFD
        out (c), a
        push hl
        ld ix, $C000
        ld de, $4000
        call load
        pop hl
        inc hl
        jr nextb
hibank: ld ix, $8000
        ld de, $4000
        call load
        ld ix, $7600
        ld de, $0A00
        call load
        ld a, $10               ; bank 0 (the codebook) at $C000
        ld bc, $7FFD
        out (c), a
        jp START

load:   ld a, $FF               ; data block
        scf
        call LD_BYTES
        ret c
        ld a, 2                 ; failed: red border, stop
        out ($FE), a
        di
        halt

banks:  defb 0, 1, 3, 4, 6, 7, $FF
